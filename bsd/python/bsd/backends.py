"""BSD adapters for the five primary decoders."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from time import perf_counter_ns

import numpy as np
import stim

from .conditioner import BSDConditioner
from .dem import (
    bits,
    complement_high_probs,
    matrices_to_dem,
)


class Status(IntEnum):
    OK_VALID = 0
    OK_LOW_CONFIDENCE = 1
    INVALID_SYNDROME = 2
    ABSTAINED = 3
    RESOURCE_CAPPED = 5
    RUNTIME_ERROR = 6


@dataclass
class DecodeResult:
    pred_obs: np.ndarray | None = None
    status: Status = Status.OK_VALID
    work_units: int = -1
    posterior: dict[int, float] | None = None
    diagnostic: dict = field(default_factory=dict)


class _BSDBackendBase:
    _reciprocal_backend = None

    def __init__(
        self,
        circuit: stim.Circuit | None,
        full_dem: stim.DetectorErrorModel | None = None,
        *,
        beta_cal: float = 1.0,
        iterations: int = 10,
        zero_iterations: int = 10,
        damping: float = 0.5,
        dirty_tol: float = 0.05,
        sector_map=None,
        two_pass: bool = False,
        reciprocal: bool = False,
        recip_z_iters: int = 10,
        recip_x_iters: int = 10,
        recip_gate_llr: float = 0.0,
    ):
        reciprocal = bool(two_pass or reciprocal)
        if reciprocal and self._reciprocal_backend is None:
            raise ValueError("BSD-2P two-pass decoding requires a backend that returns fault representatives")
        self.conditioner = BSDConditioner(
            circuit,
            full_dem,
            sector_map=sector_map,
            beta_cal=beta_cal,
            damping=damping,
            iterations=iterations,
            zero_iterations=zero_iterations,
            dirty_tol=dirty_tol,
            two_pass=two_pass,
            reciprocal=reciprocal,
            recip_z_iters=recip_z_iters,
            recip_x_iters=recip_x_iters,
            recip_gate_llr=recip_gate_llr,
        )
        self.graph = self.conditioner.graph
        self.nl = self.graph.nl
        self.n_z = len(self.graph.primary)

    def _bind_reciprocal(self):
        if self.conditioner.reciprocal_engine is not None:
            from .reciprocal import ReciprocalDecoder

            self.decode_shot = ReciprocalDecoder(self, self._reciprocal_backend).decode

    def decode_batch(self, det_matrix: np.ndarray) -> list[DecodeResult]:
        return [self.decode_shot(row) for row in det_matrix]


class BSDMWPM(_BSDBackendBase):
    """BSD + PyMatching 2 via in-place dirty-edge reweighting and dirty-only restore.

    ``reg_strength`` regularizes the information the opposite (witness) sector propagates to the primary
    matching graph, as the regularization strength of correlated matching (``global_reg_strength`` of
    PyMatching) does for the reweighting after the first matching pass: correlated matching lowers the weight
    of an edge to that of ``min(0.5, s * P(edge | witness))``, and never raises it. Here, when the witness
    syndrome raises the probability of a primary edge above its quiet value (its probability given a quiet
    witness syndrome), the conditioned probability is multiplied by ``s``, and kept at least at the quiet
    value: ``p = max(p_quiet, s * p_dyn)``. Probabilities that the witness lowers are kept, since correlated
    matching has no counterpart for them. ``reg_strength = 1`` is standard BSD-MWPM, and smaller values
    propagate less of the witness information, down to the quiet primary graph (``reg_strength -> 0``).
    """

    _reciprocal_backend = "mwpm"

    def __init__(
        self,
        circuit: stim.Circuit | None,
        full_dem: stim.DetectorErrorModel | None = None,
        *,
        reg_strength: float = 1.0,
        **kwargs,
    ):
        import pymatching

        if not (np.isfinite(reg_strength) and reg_strength > 0.0):
            raise ValueError("reg_strength must be positive")
        self.reg_strength = float(reg_strength)
        super().__init__(circuit, full_dem, **kwargs)
        if self.reg_strength != 1.0 and self.conditioner.reciprocal_engine is not None:
            raise NotImplementedError("reg_strength is not implemented for BSD-2P two-pass decoding")
        g = self.graph
        seen: set[tuple[int, ...]] = set()
        self.pm = pymatching.Matching()
        self.edges_meta: list[tuple[int, int | None, set[int], float]] = []
        for j, (rows, lmask, p) in enumerate(zip(g.z_supps, g.z_ls, self.conditioner.quiet_priors)):
            if len(rows) == 0 or len(rows) > 2:
                raise ValueError(f"Primary column {j} has non-graphlike degree {len(rows)}")
            if rows in seen:
                raise ValueError(f"Duplicate primary detector support {rows} in matching graph")
            seen.add(rows)
            fids = {b for b in range(self.nl) if (lmask >> b) & 1}
            p_c = float(np.clip(p, 1e-15, 1.0 - 1e-15))
            w = float(np.log((1.0 - p_c) / p_c))
            if len(rows) == 1:
                self.pm.add_boundary_edge(
                    rows[0],
                    fault_ids=fids,
                    weight=w,
                    error_probability=min(p_c, 0.5),
                    merge_strategy="replace",
                )
                self.edges_meta.append((rows[0], None, fids, w))
            else:
                self.pm.add_edge(
                    rows[0],
                    rows[1],
                    fault_ids=fids,
                    weight=w,
                    error_probability=min(p_c, 0.5),
                    merge_strategy="replace",
                )
                self.edges_meta.append((rows[0], rows[1], fids, w))
        self.pm.ensure_num_fault_ids(self.nl)
        self._quiet_weights = np.array([edge[3] for edge in self.edges_meta], dtype=np.float64)
        self._quiet_probs = np.clip(np.asarray(self.conditioner.quiet_priors, dtype=np.float64), 1e-15, 1.0 - 1e-15)
        self._ug = getattr(self.pm, "_matching_graph", None)
        self._has_fast_weights = hasattr(self._ug, "set_edge_weights_by_index")
        if self._has_fast_weights:
            # Warm-compile internal C++ Mwpm once so shot #1 hits the zero-rebuild direct mutator.
            _ = self.pm.decode(np.zeros(len(g.primary), dtype=np.uint8))
        self._bind_reciprocal()

    def _regularized(self, dirty_indices: np.ndarray, p_dyn_dirty: np.ndarray) -> np.ndarray:
        """Return the conditioned probabilities of the dirty edges, regularized with ``reg_strength``."""
        probs = np.clip(p_dyn_dirty, 1e-15, 1.0 - 1e-15)
        if self.reg_strength == 1.0 or probs.size == 0:
            return probs
        quiet = self._quiet_probs[np.asarray(dirty_indices, dtype=np.int64)]
        raised = probs > quiet
        return np.where(raised, np.maximum(quiet, self.reg_strength * probs), probs)

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        cond = self.conditioner.condition_shot(det_row)
        if not cond.reachable or cond.s_z is None:
            return DecodeResult(status=Status.ABSTAINED, diagnostic={"condition_ns": cond.condition_ns})
        t0 = perf_counter_ns()
        pm = self.pm
        if self._has_fast_weights:
            idx = cond.dirty_indices.astype(np.int64, copy=False)
            s_eff = cond.s_z
            l_flip = 0
            if idx.size:
                probs = self._regularized(idx, cond.p_dyn_dirty)
                if np.any(probs > 0.5):
                    # Exact gauge complementation keeps all edge weights >= 0 so PyMatching
                    # mutates Mwpm::flooder.graph directly in O(|dirty|) without rebuilding.
                    s_eff = cond.s_z.copy()
                    probs = probs.copy()
                    g_supps = self.graph.z_supps
                    g_ls = self.graph.z_ls
                    for k in np.flatnonzero(probs > 0.5):
                        j = int(idx[k])
                        probs[k] = 1.0 - probs[k]
                        for r in g_supps[j]:
                            s_eff[r] ^= 1
                        l_flip ^= g_ls[j]
                self._ug.set_edge_weights_by_index(idx, np.log((1.0 - probs) / probs))
            try:
                pred = np.asarray(pm.decode(s_eff), dtype=np.uint8) ^ self.graph.factors.l_off
                if l_flip:
                    pred ^= bits(l_flip, self.nl)
            finally:
                if idx.size:
                    self._ug.set_edge_weights_by_index(idx, self._quiet_weights[idx])
        else:
            emeta = self.edges_meta
            probs = self._regularized(cond.dirty_indices, cond.p_dyn_dirty)
            weights = np.log((1.0 - probs) / probs)
            try:
                for j, w in zip(cond.dirty_indices, weights):
                    u, v, fids, _ = emeta[int(j)]
                    if v is None:
                        pm.add_boundary_edge(u, fault_ids=fids, weight=w, merge_strategy="replace")
                    else:
                        pm.add_edge(u, v, fault_ids=fids, weight=w, merge_strategy="replace")
                pred = np.asarray(pm.decode(cond.s_z), dtype=np.uint8) ^ self.graph.factors.l_off
            finally:
                for j in cond.dirty_indices:
                    u, v, fids, w_q = emeta[int(j)]
                    if v is None:
                        pm.add_boundary_edge(u, fault_ids=fids, weight=w_q, merge_strategy="replace")
                    else:
                        pm.add_edge(u, v, fault_ids=fids, weight=w_q, merge_strategy="replace")
        return DecodeResult(
            pred_obs=pred,
            status=Status.OK_VALID,
            diagnostic={
                "condition_ns": cond.condition_ns,
                "backend_ns": perf_counter_ns() - t0,
                "dirty_count": int(len(cond.dirty_indices)),
            },
        )


class BSDChromobius(_BSDBackendBase):
    """BSD + Chromobius on 2D color codes."""

    def __init__(
        self,
        circuit: stim.Circuit | None,
        full_dem: stim.DetectorErrorModel | None = None,
        *,
        dem_xz: stim.DetectorErrorModel,
        **kwargs,
    ):
        super().__init__(circuit, full_dem, **kwargs)
        g = self.graph
        prim_set = set(int(d) for d in g.primary)
        prim_map = {int(d): i for i, d in enumerate(g.primary)}
        z_lookup = {lbl: idx for idx, lbl in enumerate(g.z_labels)}

        self.det_hdr = stim.DetectorErrorModel()
        self.xz_err_specs: list[tuple[int, float, list]] = []
        unmatched = 0
        for inst in dem_xz.flattened():
            if inst.type == "detector":
                args = inst.args_copy()
                if len(args) == 4:
                    # Native Chromobius 4-coordinate format [x, y, t, color_basis in 0..5]
                    self.det_hdr.append("detector", args, inst.targets_copy())
                elif len(args) >= 5:
                    # color_code_stim 5-coordinate format [x, y, t, basis, color, ...]
                    x, y, t, basis, color, *extra = args
                    if basis not in (0, 2) or color not in (0, 1, 2):
                        raise ValueError(f"Unsupported color detector annotation: {inst}")
                    self.det_hdr.append(
                        "detector", [x, y, t, color + (3 if basis == 2 else 0), *extra], inst.targets_copy()
                    )
                else:
                    raise ValueError(f"Unsupported color detector annotation: {inst}")
            elif inst.type == "error":
                p0 = float(inst.args_copy()[0])
                targs = inst.targets_copy()
                ds = [t.val for t in targs if t.is_relative_detector_id()]
                ls = [t.val for t in targs if t.is_logical_observable_id()]
                if ds and all(d in prim_set for d in ds):
                    dm = 0
                    for d in ds:
                        dm ^= 1 << prim_map[d]
                    lm = 0
                    for l in ls:
                        lm ^= 1 << l
                    z_idx = z_lookup.get((dm, lm), -1)
                    if z_idx < 0:
                        unmatched += 1
                    self.xz_err_specs.append((z_idx, p0, targs))
                else:
                    self.xz_err_specs.append((-1, p0, targs))
        if unmatched:
            raise RuntimeError(f"Chromobius primary DEM had {unmatched} unmatched columns")
        self.prim_idx_arr = g.primary
        self.nd_full = int(g.D.shape[0])
        # Pre-compile exact quiet-prior Chromobius decoder for zero-overhead s_x == 0 fast path.
        import chromobius

        self._quiet_p_eff = np.clip(self.conditioner.quiet_priors, 1e-12, 0.499999)
        self._quiet_has_high = bool(np.any(self.conditioner.quiet_priors > 0.5))
        # Map each primary column z_idx -> DEM error indices in dem_q for zero-rebuild in-place Chromobius updates.
        self._z_to_dem_errs: list[list[int]] = [[] for _ in range(len(g.z_labels))]
        for dem_idx, (z_idx, _p0, _targs) in enumerate(self.xz_err_specs):
            if z_idx >= 0:
                self._z_to_dem_errs[z_idx].append(dem_idx)
        if not self._quiet_has_high:
            dem_q = self.det_hdr.copy()
            for z_idx, p0, targs in self.xz_err_specs:
                dem_q.append("error", float(self._quiet_p_eff[z_idx]) if z_idx >= 0 else p0, targs)
            self._quiet_dec = chromobius.compile_decoder_for_dem(dem_q)
            self._has_fast_chromo = hasattr(self._quiet_dec, "predict_obs_flips_with_prob_updates")
        else:
            self._quiet_dec = None
            self._has_fast_chromo = False

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        import chromobius

        cond = self.conditioner.condition_shot(det_row)
        if not cond.reachable or cond.s_z is None:
            return DecodeResult(status=Status.ABSTAINED, diagnostic={"condition_ns": cond.condition_ns})
        t0 = perf_counter_ns()
        g = self.graph
        if cond.dirty_indices.size == 0 and self._quiet_dec is not None:
            s_eff = cond.s_z
            if not np.any(s_eff):
                return DecodeResult(
                    pred_obs=g.factors.l_off.copy(),
                    status=Status.OK_VALID,
                    diagnostic={"condition_ns": cond.condition_ns, "backend_ns": perf_counter_ns() - t0},
                )
            s_full = np.zeros(self.nd_full, dtype=np.uint8)
            s_full[self.prim_idx_arr] = s_eff
            out = self._quiet_dec.predict_obs_flips_from_dets_bit_packed(
                np.packbits(s_full, bitorder="little")
            )
            pred = np.unpackbits(out, count=self.nl, bitorder="little") ^ g.factors.l_off
            return DecodeResult(
                pred_obs=pred,
                status=Status.OK_VALID,
                diagnostic={"condition_ns": cond.condition_ns, "backend_ns": perf_counter_ns() - t0},
            )
        if self._has_fast_chromo and self._quiet_dec is not None:
            idx = cond.dirty_indices
            probs = np.clip(cond.p_dyn_dirty, 1e-12, 1.0 - 1e-12)
            s_eff = cond.s_z
            l_flip = 0
            if np.any(probs > 0.5):
                s_eff = cond.s_z.copy()
                probs = probs.copy()
                g_supps = g.z_supps
                g_ls = g.z_ls
                for k in np.flatnonzero(probs > 0.5):
                    j = int(idx[k])
                    probs[k] = 1.0 - probs[k]
                    for r in g_supps[j]:
                        s_eff[r] ^= 1
                    l_flip ^= g_ls[j]
            if not np.any(s_eff):
                pred = bits(l_flip, self.nl) ^ g.factors.l_off
                return DecodeResult(
                    pred_obs=pred,
                    status=Status.OK_VALID,
                    diagnostic={"condition_ns": cond.condition_ns, "backend_ns": perf_counter_ns() - t0},
                )
            probs = np.clip(probs, 1e-12, 0.499999)
            z2d = self._z_to_dem_errs
            err_idx_list: list[int] = []
            err_p_list: list[float] = []
            for j, pv in zip(idx.tolist(), probs.tolist()):
                for di in z2d[j]:
                    err_idx_list.append(di)
                    err_p_list.append(pv)
            s_full = np.zeros(self.nd_full, dtype=np.uint8)
            s_full[self.prim_idx_arr] = s_eff
            out = self._quiet_dec.predict_obs_flips_with_prob_updates(
                np.packbits(s_full, bitorder="little"),
                np.asarray(err_idx_list, dtype=np.int64),
                np.asarray(err_p_list, dtype=np.float64),
            )
            pred = (
                np.unpackbits(out, count=self.nl, bitorder="little") ^ bits(l_flip, self.nl) ^ g.factors.l_off
            )
            return DecodeResult(
                pred_obs=pred,
                status=Status.OK_VALID,
                diagnostic={"condition_ns": cond.condition_ns, "backend_ns": perf_counter_ns() - t0},
            )
        p_dyn = self.conditioner.quiet_priors.copy()
        if cond.dirty_indices.size:
            p_dyn[cond.dirty_indices] = cond.p_dyn_dirty
        s_eff, l_flip, p_eff = complement_high_probs(p_dyn, g.z_supps, g.z_ls, cond.s_z, ceiling=0.499999)
        if not np.any(s_eff):
            pred = bits(l_flip, self.nl) ^ g.factors.l_off
            return DecodeResult(
                pred_obs=pred,
                status=Status.OK_VALID,
                diagnostic={"condition_ns": cond.condition_ns, "backend_ns": perf_counter_ns() - t0},
            )
        dem_dyn = self.det_hdr.copy()
        for z_idx, p0, targs in self.xz_err_specs:
            dem_dyn.append("error", float(p_eff[z_idx]) if z_idx >= 0 else p0, targs)
        dec = chromobius.compile_decoder_for_dem(dem_dyn)
        s_full = np.zeros(self.nd_full, dtype=np.uint8)
        s_full[self.prim_idx_arr] = s_eff
        out = dec.predict_obs_flips_from_dets_bit_packed(np.packbits(s_full, bitorder="little"))
        pred = np.unpackbits(out, count=self.nl, bitorder="little") ^ bits(l_flip, self.nl) ^ g.factors.l_off
        return DecodeResult(
            pred_obs=pred,
            status=Status.OK_VALID,
            diagnostic={"condition_ns": cond.condition_ns, "backend_ns": perf_counter_ns() - t0},
        )


class BSDBPOSD(_BSDBackendBase):
    """BSD + `ldpc.BpOsdDecoder` via native in-place `update_channel_probs`."""

    _reciprocal_backend = "bposd"

    def __init__(
        self,
        circuit: stim.Circuit | None,
        full_dem: stim.DetectorErrorModel | None = None,
        *,
        max_iter: int = 100,
        osd_order: int = 10,
        bp_method: str = "product_sum",
        ms_scaling_factor: float = 0.625,
        **kwargs,
    ):
        from ldpc import BpOsdDecoder

        super().__init__(circuit, full_dem, **kwargs)
        g = self.graph
        self.zD_csr = g.zD.tocsr()
        self.zL_csr = g.zL.tocsr()
        osd_kw: dict = dict(
            error_channel=np.clip(self.conditioner.quiet_priors, 1e-12, 0.5).tolist(),
            max_iter=int(max_iter),
            bp_method=str(bp_method),
            osd_method="osd_cs" if osd_order > 0 else "osd_0",
            osd_order=int(osd_order),
            omp_thread_count=1,
        )
        if bp_method == "minimum_sum":
            osd_kw["ms_scaling_factor"] = float(ms_scaling_factor)
        self.bposd = BpOsdDecoder(g.zD.tocsc(), **osd_kw)
        self._bind_reciprocal()

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        s_z, p_dyn, cond_ns = self.conditioner.condition_shot_full(det_row)
        if s_z is None:
            return DecodeResult(status=Status.ABSTAINED, diagnostic={"condition_ns": cond_ns})
        t0 = perf_counter_ns()
        g = self.graph
        s_eff, l_flip, p_eff = complement_high_probs(p_dyn, g.z_supps, g.z_ls, s_z, ceiling=0.499999)
        if not np.any(s_eff):
            pred = bits(l_flip, self.nl) ^ g.factors.l_off
            return DecodeResult(
                pred_obs=pred,
                status=Status.OK_VALID,
                work_units=0,
                diagnostic={
                    "condition_ns": cond_ns,
                    "backend_ns": perf_counter_ns() - t0,
                    "bp_converged": True,
                },
            )
        self.bposd.update_channel_probs(p_eff.tolist())
        ehat = np.asarray(self.bposd.decode(s_eff), dtype=np.uint8)
        syn = np.asarray((self.zD_csr @ ehat) % 2, dtype=np.uint8).ravel()
        if not np.array_equal(syn, s_eff):
            return DecodeResult(
                status=Status.INVALID_SYNDROME,
                diagnostic={"condition_ns": cond_ns, "backend_ns": perf_counter_ns() - t0},
            )
        pred = (
            np.asarray((self.zL_csr @ ehat) % 2, dtype=np.uint8).ravel()
            ^ bits(l_flip, self.nl)
            ^ g.factors.l_off
        )
        return DecodeResult(
            pred_obs=pred,
            status=Status.OK_VALID,
            work_units=int(self.bposd.iter),
            diagnostic={
                "condition_ns": cond_ns,
                "backend_ns": perf_counter_ns() - t0,
                "bp_converged": bool(self.bposd.converge),
            },
        )


class BSDTesseract(_BSDBackendBase):
    """BSD + Tesseract-Def best-first A* search on conditioned primary-sector DEM."""

    _reciprocal_backend = "tesseract"

    def __init__(
        self,
        circuit: stim.Circuit | None,
        full_dem: stim.DetectorErrorModel | None = None,
        *,
        det_beam: int = 15,
        pqlimit: int = 200_000,
        beam_climbing: bool = True,
        num_det_orders: int = 16,
        seed: int = 2384753,
        **kwargs,
    ):
        super().__init__(circuit, full_dem, **kwargs)
        self.t_cfg = dict(
            det_beam=int(det_beam),
            pqlimit=int(pqlimit),
            beam_climbing=bool(beam_climbing),
            no_revisit_dets=True,
            num_det_orders=int(num_det_orders),
            seed=int(seed),
            merge_errors=False,
        )
        self.zD_csr = self.graph.zD.tocsr()
        self.zL_csr = self.graph.zL.tocsr()
        self._quiet_clipped = np.clip(self.conditioner.quiet_priors, 1e-12, 0.499999)
        self._persistent_tess = None
        if np.all(self.conditioner.quiet_priors <= 0.5):
            from tesseract_decoder import tesseract as t_mod, utils as t_utils

            base_dem = matrices_to_dem(self.graph.zD, self.graph.zL, self._quiet_clipped)
            cand = t_mod.TesseractConfig(
                dem=base_dem, det_order_method=t_utils.Index, **self.t_cfg
            ).compile_decoder()
            if hasattr(cand, "decode_with_probability_updates") and len(cand.errors) == len(
                self.graph.z_labels
            ):
                self._persistent_tess = cand
        # Tesseract reads DEM text. Reuse the canonical target order and round-trip every binary64 prior.
        model = matrices_to_dem(self.graph.zD, self.graph.zL, np.full(len(self.graph.z_labels), 0.5))
        self._dem_template = str(model).replace("error(0.5)", "error(%.17g)")
        self._bind_reciprocal()

    def _compile_tesseract(self, priors):
        from tesseract_decoder import tesseract as t_mod, utils as t_utils

        dem = self._dem_template % tuple(memoryview(priors))
        return t_mod.TesseractConfig(dem=dem, det_order_method=t_utils.Index, **self.t_cfg).compile_decoder()

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        s_z, p_dyn, cond_ns = self.conditioner.condition_shot_full(det_row)
        if s_z is None:
            return DecodeResult(status=Status.ABSTAINED, diagnostic={"condition_ns": cond_ns})
        t0 = perf_counter_ns()
        g = self.graph
        s_eff, l_flip, p_eff = complement_high_probs(p_dyn, g.z_supps, g.z_ls, s_z, ceiling=0.499999)
        if not np.any(s_eff):
            pred = bits(l_flip, self.nl) ^ g.factors.l_off
            return DecodeResult(
                pred_obs=pred,
                status=Status.OK_VALID,
                diagnostic={"condition_ns": cond_ns, "backend_ns": perf_counter_ns() - t0},
            )
        if self._persistent_tess is not None:
            p_clip = np.clip(p_eff, 1e-12, 0.499999)
            dirty = np.flatnonzero(p_clip != self._quiet_clipped).astype(np.int64, copy=False)
            indices, low = self._persistent_tess.decode_with_probability_updates(
                s_eff.astype(bool, copy=False), dirty, np.ascontiguousarray(p_clip[dirty], dtype=np.float64)
            )
            low = bool(low)
        else:
            dec = self._compile_tesseract(p_eff)
            dec.decode(s_eff)
            indices = dec.predicted_errors_buffer
            low = bool(dec.low_confidence_flag)
        if not len(indices):
            return DecodeResult(
                status=Status.RESOURCE_CAPPED,
                diagnostic={
                    "condition_ns": cond_ns,
                    "backend_ns": perf_counter_ns() - t0,
                    "low_confidence_flag": low,
                },
            )
        ehat = np.zeros(len(g.z_labels), dtype=np.uint8)
        np.bitwise_xor.at(ehat, np.asarray(indices, dtype=np.intp), 1)
        if not np.array_equal(np.asarray((self.zD_csr @ ehat) % 2, dtype=np.uint8).ravel(), s_eff):
            return DecodeResult(status=Status.INVALID_SYNDROME, diagnostic={"condition_ns": cond_ns})
        pred = (
            np.asarray((self.zL_csr @ ehat) % 2, dtype=np.uint8).ravel()
            ^ bits(l_flip, self.nl)
            ^ g.factors.l_off
        )
        return DecodeResult(
            pred_obs=pred,
            status=Status.OK_LOW_CONFIDENCE if low else Status.OK_VALID,
            diagnostic={
                "condition_ns": cond_ns,
                "backend_ns": perf_counter_ns() - t0,
                "low_confidence_flag": low,
            },
        )


class BSDRelayBP(_BSDBackendBase):
    """BSD + Relay-BP (zero fallback) on conditioned primary-sector DEM."""

    _reciprocal_backend = "relay"

    def __init__(
        self,
        circuit: stim.Circuit | None,
        full_dem: stim.DetectorErrorModel | None = None,
        *,
        pre_iter: int = 80,
        num_sets: int = 600,
        set_max_iter: int = 60,
        stop_nconv: int = 5,
        gamma0: float = 0.125,
        gamma_dist_interval: tuple[float, float] = (-0.24, 0.66),
        seed: int = 0,
        **kwargs,
    ):
        super().__init__(circuit, full_dem, **kwargs)
        self.relay_cfg = dict(
            pre_iter=int(pre_iter),
            num_sets=int(num_sets),
            set_max_iter=int(set_max_iter),
            stop_nconv=int(stop_nconv),
            gamma0=float(gamma0),
            gamma_dist_interval=(float(gamma_dist_interval[0]), float(gamma_dist_interval[1])),
            seed=int(seed),
        )
        self.zD_csr = self.graph.zD.tocsr()
        self.zL_csr = self.graph.zL.tocsr()
        # Relay imports sparse matrices element by element. Small byte matrices fit in L1.
        self._relay_checks = (
            self.zD_csr.toarray() if self.n_z * self.zD_csr.shape[1] <= 32768 else self.zD_csr
        )
        import relay_bp

        q_clip = np.clip(self.conditioner.quiet_priors, 1e-12, 0.499999)
        cand = relay_bp.RelayDecoderF32(self.zD_csr, q_clip, **self.relay_cfg)
        self._persistent_relay = cand if hasattr(cand, "set_error_priors") else None
        self._bind_reciprocal()

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        import relay_bp

        s_z, p_dyn, cond_ns = self.conditioner.condition_shot_full(det_row)
        if s_z is None:
            return DecodeResult(status=Status.ABSTAINED, diagnostic={"condition_ns": cond_ns})
        t0 = perf_counter_ns()
        g = self.graph
        s_eff, l_flip, p_eff = complement_high_probs(p_dyn, g.z_supps, g.z_ls, s_z, ceiling=0.499999)
        if self._persistent_relay is not None:
            p_clip = np.ascontiguousarray(np.clip(p_eff, 1e-12, 0.499999), dtype=np.float64)
            self._persistent_relay.set_error_priors(p_clip)
            res = self._persistent_relay.decode_detailed(s_eff)
        else:
            dec = relay_bp.RelayDecoderF32(self._relay_checks, p_eff, **self.relay_cfg)
            res = dec.decode_detailed(s_eff)
        ehat = np.asarray(res.decoding, dtype=np.uint8)
        if (not res.success) or not np.array_equal(
            np.asarray((self.zD_csr @ ehat) % 2, dtype=np.uint8).ravel(), s_eff
        ):
            return DecodeResult(
                status=Status.INVALID_SYNDROME,
                work_units=int(res.iterations),
                diagnostic={
                    "condition_ns": cond_ns,
                    "backend_ns": perf_counter_ns() - t0,
                    "bp_converged": bool(res.success),
                },
            )
        pred = (
            np.asarray((self.zL_csr @ ehat) % 2, dtype=np.uint8).ravel()
            ^ bits(l_flip, self.nl)
            ^ g.factors.l_off
        )
        return DecodeResult(
            pred_obs=pred,
            status=Status.OK_VALID,
            work_units=int(res.iterations),
            diagnostic={
                "condition_ns": cond_ns,
                "backend_ns": perf_counter_ns() - t0,
                "bp_converged": True,
            },
        )


def make_decoder(
    backend: str,
    circuit: stim.Circuit | None,
    full_dem: stim.DetectorErrorModel | None = None,
    **kwargs,
) -> _BSDBackendBase:
    """Instantiate any of the paper backends."""
    table = {
        "mwpm": BSDMWPM,
        "pymatching": BSDMWPM,
        "chromobius": BSDChromobius,
        "bp_osd": BSDBPOSD,
        "bposd": BSDBPOSD,
        "tesseract": BSDTesseract,
        "relay_bp": BSDRelayBP,
        "relay": BSDRelayBP,
    }
    key = backend.lower().replace("-", "_")
    if key not in table:
        raise KeyError(f"Unknown backend {backend!r}; choose from {sorted(table)}")
    return table[key](circuit, full_dem, **kwargs)
