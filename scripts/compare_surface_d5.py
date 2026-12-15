"""Per-round logical error rate of MWPM, (regularized) correlated MWPM, (regularized) BSD-MWPM and BeliefMatching.

Rotated surface code Z memory, d rounds, uniform circuit-level depolarizing noise, swept over p.
Regularized correlated matching uses `global_reg_strength` from the custom PyMatching fork
(1.0 is standard correlated matching). Regularized BSD-MWPM uses `reg_strength` of `bsd.BSDMWPM`, the
counterpart for the witness information BSD propagates to the primary matching graph (1.0 is BSD-MWPM). At each p, shots are sampled until MWPM reaches
--target-errors logical errors (default 500); every decoder decodes exactly those shots.

Also decodes, at each p, every combination of t = (d-1)/2 distinct DEM error mechanisms with every
decoder and counts the misdecoded ones; a decoder that reaches the full circuit distance corrects all.

Writes a CSV of the results and a plot against p: the per-round logical error rate (top left), its
ratio to MWPM (top right) and the number of misdecoded weight-t fault combinations (bottom).

    uv pip install -e ~/projects/PyMatching    # custom fork with global_reg_strength
    python scripts/compare_surface_d5.py --target-errors 500

To load a pymatching extension built with the vendored in-place weight hook (fast BSD-MWPM) without installing
it, set BSD_PYMATCHING_SO to its `_cpp_pymatching*.so`. --jobs decodes the values of p in parallel processes.
"""

import argparse
import csv
import inspect
from itertools import combinations, islice
from math import comb
import os
from pathlib import Path
import sys
import warnings

for variable in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

if os.environ.get("BSD_PYMATCHING_SO"):  # load the patched extension module before the pymatching package
    import importlib.util

    _spec = importlib.util.spec_from_file_location("pymatching._cpp_pymatching", os.environ["BSD_PYMATCHING_SO"])
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _module
    _spec.loader.exec_module(_module)
    import pymatching

    pymatching._cpp_pymatching = _module
import pymatching
import sinter
from bsd import BSDMWPM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from circuits import build_circuit_spec
from decoders import DEFAULT_BETA, DEFAULT_T, _BSDWrapper, make_decoder

BATCH = 4096
COMBO_BATCH = 16384
DEFAULT_PS = np.logspace(np.log10(5e-4), np.log10(1e-3), 4)  # 5e-4, 6.3e-4, 7.9e-4, 1e-3
DEFAULT_STRENGTHS = [0.5, 0.6, 0.7, 0.8, 0.9]  # 1.0 is plain correlated MWPM, always run
DEFAULT_BSD_STRENGTHS = []  # reg_strength of regularized BSD-MWPM; 1.0 is plain BSD-MWPM, always run


def per_round(rate: float, rounds: int) -> float:
    return 1 - (1 - rate) ** (1 / rounds)


def check_pymatching(strengths: list[float]) -> None:
    if strengths and "global_reg_strength" not in inspect.signature(pymatching.Matching.decode_batch).parameters:
        raise SystemExit(
            f"pymatching {pymatching.__version__} at {Path(pymatching.__file__).parent} has no "
            "`global_reg_strength`; install the custom fork: uv pip install -e ~/projects/PyMatching"
        )
    if not hasattr(pymatching._cpp_pymatching.MatchingGraph, "set_edge_weights_by_index"):
        warnings.warn(
            "this pymatching lacks the vendored in-place weight hook, so BSD-MWPM and BeliefMatching "
            "rebuild the matching graph each shot: results are unchanged but those decoders are slower",
            stacklevel=2,
        )


class RegCorrMWPM:
    """Correlated MWPM with a global regularization strength, sharing one Matching graph."""

    def __init__(self, corr, strength: float):
        self.pm, self.strength = corr.pm, strength

    def decode_batch(self, dets, record_times=False):
        preds = self.pm.decode_batch(dets, enable_correlations=True, global_reg_strength=self.strength)
        return np.asarray(preds, dtype=np.uint8), None, None


def build_decoders(spec, strengths: list[float], bsd_strengths: list[float] = (),
                   belief_matching: bool = True) -> list[tuple[str, str, float | None, object]]:
    """Return (key, label, reg_strength, decoder) tuples."""
    corr = make_decoder(spec, "corr_mwpm")
    decs = [("mwpm", "MWPM", None, make_decoder(spec, "mwpm"))]
    for s in sorted(strengths):
        decs.append(("reg_corr_mwpm", f"Corr. MWPM, λ = {s:g}", s, RegCorrMWPM(corr, s)))
    decs.append(("corr_mwpm", "Corr. MWPM, λ = 1", 1.0, corr))
    for s in sorted(bsd_strengths):
        bsd = BSDMWPM(spec.circuit, spec.dem_full, beta_cal=DEFAULT_BETA[spec.family], iterations=DEFAULT_T,
                      reg_strength=s)
        decs.append(("reg_bsd_mwpm", f"BSD-MWPM, s = {s:g}", s, _BSDWrapper(bsd, spec.circuit.num_observables)))
    decs.append(("bsd_mwpm", "BSD-MWPM" + (", s = 1" if bsd_strengths else ""), 1.0 if bsd_strengths else None,
                 make_decoder(spec, "bsd_mwpm")))
    if belief_matching:
        decs.append(("belief_matching", "BeliefMatching", None, make_decoder(spec, "belief_matching")))
    return decs


def dem_fault_matrices(spec) -> tuple[np.ndarray, np.ndarray]:
    """Detector and observable bits of each distinct error mechanism of the undecomposed DEM."""
    supports = {}
    for inst in spec.dem_full.flattened():
        if inst.type != "error":
            continue
        targets = inst.targets_copy()
        dets = tuple(sorted(t.val for t in targets if t.is_relative_detector_id()))
        obs = tuple(sorted(t.val for t in targets if t.is_logical_observable_id()))
        if dets or obs:
            supports[(dets, obs)] = None
    H = np.zeros((len(supports), spec.circuit.num_detectors), dtype=np.uint8)
    L = np.zeros((len(supports), spec.circuit.num_observables), dtype=np.uint8)
    for k, (dets, obs) in enumerate(supports):
        H[k, list(dets)] = 1
        L[k, list(obs)] = 1
    return H, L


def count_weight_t_failures(decs, spec, t: int) -> tuple[int, np.ndarray]:
    """Decode every combination of t distinct DEM error mechanisms; return (#combos, misdecoded per decoder)."""
    H, L = dem_fault_matrices(spec)
    total = comb(len(H), t)
    failures = np.zeros(len(decs), dtype=np.int64)
    combos = combinations(range(len(H)), t)
    done = 0
    while True:
        chunk = list(islice(combos, COMBO_BATCH))
        if not chunk:
            break
        idx = np.array(chunk, dtype=np.int64)
        dets = np.bitwise_xor.reduce(H[idx], axis=1)
        obs = np.bitwise_xor.reduce(L[idx], axis=1)
        for i, (*_, dec) in enumerate(decs):
            pred, _, _ = dec.decode_batch(dets, record_times=False)
            failures[i] += int(np.count_nonzero(np.any(pred != obs, axis=1)))
        done += len(idx)
        if done % (20 * COMBO_BATCH) < COMBO_BATCH or done == total:
            print(f"  p={spec.p:.3e}: weight-{t} combos {done:,}/{total:,}", flush=True)
    return total, failures


def run_point(distance: int, p: float, strengths: list[float], target_errors: int, max_shots: int,
              seed: int, exhaustive: bool, bsd_strengths: list[float] = (), belief_matching: bool = True) -> list[dict]:
    """Sample until MWPM has `target_errors` logical errors (or `max_shots`); all decoders see those shots."""
    spec = build_circuit_spec(f"surface_d{distance}", p)
    decs = build_decoders(spec, strengths, bsd_strengths, belief_matching)
    assert decs[0][0] == "mwpm"
    sampler = spec.circuit.compile_detector_sampler(seed=seed)
    errors = np.zeros(len(decs), dtype=np.int64)
    shots = 0
    next_report = 0
    while errors[0] < target_errors and shots < max_shots:
        dets, obs = sampler.sample(min(BATCH, max_shots - shots), separate_observables=True)
        dets = dets.astype(np.uint8)
        # MWPM first: cut the batch right after the shot that brings MWPM to the target.
        pred, _, _ = decs[0][3].decode_batch(dets, record_times=False)
        failed = np.any(pred != obs, axis=1)
        cum = errors[0] + np.cumsum(failed)
        if cum[-1] >= target_errors:
            n = int(np.argmax(cum >= target_errors)) + 1
            dets, obs, failed = dets[:n], obs[:n], failed[:n]
        errors[0] += int(np.count_nonzero(failed))
        for i, (*_, dec) in enumerate(decs[1:], start=1):
            pred, _, _ = dec.decode_batch(dets, record_times=False)
            errors[i] += int(np.count_nonzero(np.any(pred != obs, axis=1)))
        shots += len(dets)
        if shots >= next_report:
            print(f"  p={spec.p:.3e}: {shots:,} shots, MWPM errors {errors[0]}/{target_errors}", flush=True)
            next_report += 50 * BATCH
    t = (spec.distance - 1) // 2
    if exhaustive:
        n_combos, t_failures = count_weight_t_failures(decs, spec, t)
    rows = []
    for i, ((key, label, strength, _), err) in enumerate(zip(decs, errors)):
        fit = sinter.fit_binomial(num_hits=int(err), num_shots=shots, max_likelihood_factor=1000)
        rows.append(dict(
            decoder=key,
            label=label,
            reg_strength="" if strength is None else strength,
            distance=spec.distance,
            rounds=spec.rounds,
            p=spec.p,
            shots=shots,
            errors=int(err),
            ler_per_round=per_round(fit.best, spec.rounds),
            ler_per_round_low=per_round(fit.low, spec.rounds),
            ler_per_round_high=per_round(fit.high, spec.rounds),
            t=t,
            t_combos=n_combos if exhaustive else "",
            t_misdecoded=int(t_failures[i]) if exhaustive else "",
        ))
        extra = f", weight-{t} misdecoded = {t_failures[i]} / {n_combos}" if exhaustive else ""
        print(f"p={spec.p:.3e} {label:>22}: {err:>7} / {shots} errors, "
              f"LER/round = {rows[-1]['ler_per_round']:.3e}{extra}", flush=True)
    return rows


# Correlated family on one blue ramp (light = weak reweighting, dark = λ = 1); others categorical.
BLUES = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
OTHERS = {"mwpm": ("#8a8a8a", "s", "--"), "bsd_mwpm": ("#f47230", "D", "-"), "belief_matching": ("#00b894", "^", "-")}
# Regularized BSD-MWPM on one orange ramp (light = weak propagation, dark = s = 1).
ORANGES = plt.cm.Oranges


def plot(rows: list[dict], path: Path) -> None:
    """Top left: per-round LER vs p. Top right: relative to MWPM. Bottom: misdecoded weight-t combos vs p."""
    labels = list(dict.fromkeys(r["label"] for r in rows))
    corr_labels = [lab for lab in labels if lab.startswith("Corr.")]
    bsd_labels = [lab for lab in labels if lab.startswith("BSD-MWPM, s =")]
    oranges = ORANGES(np.linspace(0.3, 1.0, len(bsd_labels))) if bsd_labels else []
    blues = BLUES[-len(corr_labels):] if len(corr_labels) <= len(BLUES) else plt.cm.Blues(np.linspace(0.35, 1, len(corr_labels)))
    mwpm = {r["p"]: r["ler_per_round"] for r in rows if r["decoder"] == "mwpm"}
    ps = sorted({r["p"] for r in rows})
    r0 = rows[0]

    exhaustive = r0["t_misdecoded"] != ""
    if exhaustive:
        fig = plt.figure(figsize=(11, 8))
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.8])
        ax_l, ax_r, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
        axes = (ax_l, ax_r, ax_b)
    else:
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11, 4.5))
        axes = (ax_l, ax_r)
    for lab in labels:
        sel = sorted((r for r in rows if r["label"] == lab), key=lambda r: r["p"])
        key = sel[0]["decoder"]
        if lab in corr_labels:
            color, marker, ls = blues[corr_labels.index(lab)], "o", "-"
        elif lab in bsd_labels:
            color, marker, ls = oranges[bsd_labels.index(lab)], "D", "-"
        else:
            color, marker, ls = OTHERS[key]
        style = dict(color=color, marker=marker, ms=6, ls=ls, lw=2, zorder=3)
        p = np.array([r["p"] for r in sel])
        best = np.array([r["ler_per_round"] for r in sel])
        low = np.array([r["ler_per_round_low"] for r in sel])
        high = np.array([r["ler_per_round_high"] for r in sel])
        ok = best > 0  # no point for zero observed errors on a log axis
        ax_l.errorbar(p[ok], best[ok], yerr=[best[ok] - low[ok], high[ok] - best[ok]], capsize=3, elinewidth=1,
                      label=lab, **style)
        ref = np.array([mwpm.get(v, 0.0) for v in p])
        ok &= ref > 0
        ax_r.plot(p[ok], best[ok] / ref[ok], **style)
        if exhaustive:
            ax_b.plot(p, [r["t_misdecoded"] for r in sel], **style)

    ax_r.axhline(1.0, color="#bdbdbd", lw=1, zorder=1)
    ax_l.set_yscale("log")
    ax_l.set_ylabel("Logical error rate per round")
    ax_l.set_title("Per-round logical error rate", fontsize=10)
    ax_r.set_ylabel("LER per round / LER per round (MWPM)")
    ax_r.set_title("Relative to MWPM (same shots)", fontsize=10)
    if exhaustive:
        ax_b.set_ylim(bottom=-0.04 * max(1, max(int(r["t_misdecoded"]) for r in rows)))  # keep zeros visible
        ax_b.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax_b.set_ylabel(f"Misdecoded weight-{r0['t']} faults")
        ax_b.set_title(f"Misdecoded combinations of t = (d-1)/2 = {r0['t']} DEM error mechanisms "
                       f"(of {r0['t_combos']:,})", fontsize=10)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(ps, [f"{v:.2g}" for v in ps])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("Physical error rate p")
        ax.grid(which="major", color="#e5e5e5", lw=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax_r.legend(*ax_l.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False,
                fontsize=8)
    fig.suptitle(f"Surface code Z memory, d = {r0['distance']}, {r0['rounds']} rounds, uniform circuit noise")
    fig.text(0.99, 0.01, "Shots per p: until MWPM reaches the target error count; left bars show 99.9% intervals",
             ha="right", fontsize=7, color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distance", type=int, default=5)
    parser.add_argument("--ps", type=float, nargs="+", default=list(DEFAULT_PS))
    parser.add_argument("--strengths", type=float, nargs="*", default=DEFAULT_STRENGTHS,
                        help="global_reg_strength values below 1 (λ = 1 is always run)")
    parser.add_argument("--bsd-strengths", type=float, nargs="*", default=DEFAULT_BSD_STRENGTHS,
                        help="reg_strength values below 1 of regularized BSD-MWPM (s = 1 is always run)")
    parser.add_argument("--no-belief-matching", action="store_true", help="skip BeliefMatching (slow)")
    parser.add_argument("--jobs", type=int, default=1, help="decode the values of p in this many processes")
    parser.add_argument("--target-errors", type=int, default=500, help="stop each p when MWPM has this many errors")
    parser.add_argument("--max-shots", type=int, default=100_000_000, help="safety cap on shots per p")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-exhaustive", action="store_true",
                        help="skip decoding all combinations of (d-1)/2 DEM error mechanisms")
    parser.add_argument("--out", type=Path, default=Path("results"), help="output directory")
    args = parser.parse_args()
    strengths = [s for s in args.strengths if s != 1.0]
    check_pymatching(strengths)

    bsd_strengths = [s for s in args.bsd_strengths if s != 1.0]
    point_args = [(args.distance, float(p), strengths, args.target_errors, args.max_shots, args.seed,
                   not args.no_exhaustive, bsd_strengths, not args.no_belief_matching) for p in args.ps]
    if args.jobs > 1:
        from multiprocessing import Pool

        with Pool(min(args.jobs, len(point_args))) as pool:
            rows = [row for point in pool.starmap(run_point, point_args) for row in point]
    else:
        rows = [row for a in point_args for row in run_point(*a)]

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"surface_d{args.distance}_reg_corr" + ("_reg_bsd" if bsd_strengths else "")
    csv_path = args.out / f"{stem}.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    png_path = args.out / f"{stem}.png"
    plot(rows, png_path)
    print(f"Wrote {csv_path} and {png_path}")


if __name__ == "__main__":
    main()
