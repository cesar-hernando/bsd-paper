"""Unit tests for sector conditioning and two-pass decoding."""

import math
import numpy as np
import pytest
import stim
from bsd import BSDMWPM, BSDTesseract, BSDBPOSD, Status, make_decoder
from bsd._bsd import BetheJointScorer, ReciprocalEngine


def test_reciprocal_444_to_one_tree():
    model = stim.DetectorErrorModel("""
        error(0.1) D0 D2 L0
        error(0.1) D0 D1 D3
        error(0.1) D1
        error(0.3333333333333333) D2
        error(0.0005002501250625312) D3
    """)
    options = dict(sector_map=((2, 3), (0, 1), ()), damping=0, dirty_tol=0)
    row = np.array([1, 0, 0, 1], dtype=np.uint8)
    baseline = BSDTesseract(None, model, **options)
    for gate in (0.0, 0.75):
        decoder = BSDTesseract(None, model, reciprocal=True, recip_gate_llr=gate, **options)
        sx = row[:2]
        score = decoder.conditioner.joint_scorer
        yes, no = score.score_candidates(sx, [1], [0, 1, 2])
        assert np.exp(yes - no) == pytest.approx(444, rel=2e-4)
        np.testing.assert_array_equal(baseline.decode_shot(row).pred_obs, [1])
        result = decoder.decode_shot(row)
        np.testing.assert_array_equal(result.pred_obs, [0])
        assert result.diagnostic["arbitration_ns"] > 0


def test_native_reciprocal_shape_and_deterministic_scorer():
    engine = ReciprocalEngine([[0]], [[0]], [0.1], [0.1], [(0, 0, 0.1)])
    zero = np.array([0], dtype=np.uint8)
    one = np.array([1], dtype=np.uint8)
    baseline = np.array([0.15])
    np.testing.assert_array_equal(engine.propose(zero, one, baseline), baseline)
    assert not engine.eligible(one, baseline, [0], 0)
    with pytest.raises(ValueError, match="syndrome"):
        engine.propose(one[:0], one, baseline)
    with pytest.raises(ValueError):
        engine.eligible(one, baseline, [1], 0.75)
    score = BetheJointScorer([[0], []], [1.0], [0.0], [])
    assert score.score_candidates(np.array([1, 0], dtype=np.uint8), [], [0]) == (0.0, -np.inf)
    with pytest.raises(ValueError, match="canonical"):
        score.score_candidates(np.array([1, 0], dtype=np.uint8), [0, 0], [])


def test_native_fused_gate_and_candidate_arrays():
    xs, zs = [[0, 1], [1, 2]], [[0, 2], [1]]
    px, pz = [0.0, 0.0, 0.1], [0.0, 1 / 1999, 1 / 3]
    bridges = [(0, 0, 0.1), (1, 1, 0.1)]
    e = ReciprocalEngine(xs, zs, px, pz, bridges)
    scorer = BetheJointScorer(xs, px, pz, bridges)
    sx, sz = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    unary = np.array([0.9, 0.1, 1 / 3])
    q = e.propose(sx, sz, unary)
    expected = scorer.score_candidates(sx, [1], [0, 1, 2])
    for cols in ([0, 1, 2], np.arange(3, dtype=np.uintp), np.repeat(np.arange(3, dtype=np.uintp), 2)[1::2]):
        assert scorer.score_candidates(sx, [1], cols) == expected
        for gate in (0.0, 0.75, 1e6):
            trigger = e.eligible(sz, unary, cols, gate)
            result = e.propose_if_eligible(sx, sz, unary, cols, gate)
            if trigger:
                np.testing.assert_array_equal(result, q)
            else:
                assert result is None
    with pytest.raises(ValueError):
        e.propose_if_eligible(sx, sz, unary, [3], 0.0)
    with pytest.raises(OverflowError):
        scorer.score_candidates(sx, [-1], [])


@pytest.mark.parametrize("name", ("mwpm", "bposd", "relay_bp", "tesseract"))
def test_reciprocal_opt_in_preserves_default_and_restores_backend(name):
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=5, rounds=5, after_clifford_depolarization=0.005
    )
    rows = circuit.compile_detector_sampler(seed=818).sample(24).astype(np.uint8)
    default = make_decoder(name, circuit, circuit.detector_error_model())
    off = make_decoder(name, circuit, circuit.detector_error_model(), reciprocal=False)
    on = make_decoder(name, circuit, circuit.detector_error_model(), reciprocal=True)
    stays = make_decoder(name, circuit, circuit.detector_error_model(), reciprocal=True, recip_gate_llr=1e6)
    assert off.conditioner.reciprocal_engine is None
    assert "decode_shot" not in vars(default) and "decode_shot" not in vars(off)
    original = [meta[3] for meta in on.edges_meta] if name == "mwpm" else None
    triggered = False
    for row in rows:
        base, off_result = default.decode_shot(row), off.decode_shot(row)
        np.testing.assert_array_equal(base.pred_obs, off_result.pred_obs)
        assert base.status == off_result.status
        result = on.decode_shot(row)
        assert result.pred_obs is not None
        triggered |= "second_solve_ns" in result.diagnostic
        unchanged = stays.decode_shot(row)
        assert "second_solve_ns" not in unchanged.diagnostic
        assert unchanged.status == base.status
        np.testing.assert_array_equal(unchanged.pred_obs, base.pred_obs)
        if name == "mwpm":
            weights = [
                (on.pm.get_boundary_edge_data(a) if b is None else on.pm.get_edge_data(a, b))["weight"]
                for a, b, _, _ in on.edges_meta
            ]
            assert weights == original
    assert triggered


def tiny_engine(degree=1, weight=2.0, **options):
    from bsd import CavityEngine

    def ints(values):
        return np.asarray(values, dtype=np.int32)

    return CavityEngine(
        degree,
        2,
        2,
        ints(np.arange(degree + 1) * 2),
        ints([0, 1] * degree),
        np.array([weight, 1.3]),
        np.array([0.0, 0.5]),
        np.array([0.0, 1.0]),
        ints([0, 1]),
        ints([0, 1]),
        np.array([0.15, 1.0]),
        ints([0, 1, 2]),
        ints([0, 1]),
        **options,
    )


@pytest.mark.parametrize(
    "damping,degree,weight,iters",
    [
        (0.0, 2, 2.0, 3),
        (0.3, 2, 1.0, 6),
        (1.0, 2, 2.0, 7),
        (0.5, 15, 2.0, 10),
        (0.5, 14, 0.0, 1),
        (0.5, 1, -800.0, 2),
        (0.5, 3, 30.0, 10),
        (0.5, 3, 12.0, 10),
        (0.5, 8, 2.0, 10),
        (0.5, 2, 800.0, 2),
        (0.5, 2, 0.0, 0),
    ],
)
def test_sp_against_dense_llr(damping, degree, weight, iters):
    eng = tiny_engine(degree, weight, damping=damping, iterations=iters)
    fired = np.zeros(degree, np.uint8)
    fired[0] = 1
    weights = np.array([weight, 1.3])
    # Every check has the same two variables; its extrinsic message uses only the other one.
    messages = np.zeros((degree, 2))
    for it in range(iters):
        incoming = weights + (messages.sum(axis=0) - messages)
        product = (1 - 2 * fired.astype(float)[:, None]) * np.vectorize(math.tanh)(
            np.clip(incoming[:, ::-1] / 2, -18, 18)
        )
        new = 2 * np.vectorize(math.atanh)(np.clip(product, -1 + 1e-15, 1 - 1e-15))
        messages = new if it == 0 else (1 - damping) * new + damping * messages
    llr, raw = eng.damped_sp(fired)
    ref_raw = -messages.sum(axis=0)
    np.testing.assert_allclose(raw, ref_raw, rtol=0, atol=1e-12)
    np.testing.assert_allclose(llr, weights - raw, rtol=0, atol=1e-12)
    if iters == 0:
        eng.damped_sp(fired, 5)
    cols, probs = eng.condition_shot(fired)
    ref_cols, ref = eng.export_from_llr(llr)
    np.testing.assert_array_equal(cols, ref_cols)
    np.testing.assert_allclose(probs, ref, atol=1e-12, rtol=0)


def test_batch_undo_and_mixed_output_apis():
    eng = tiny_engine()
    shots = np.array([[1, 0, 1, 0]], dtype=np.uint8).T
    quiet = eng.quiet
    external = quiet.copy()
    expected = np.stack([eng.condition_shot_full(row)[0] for row in shots])
    np.testing.assert_array_equal(eng.condition_batch(shots[::-1]), expected[::-1])
    assert eng.condition_batch(shots[:0]).shape == (0, 2)
    eng.condition_into(shots[0], external)
    eng.condition_shot_weights(shots[0])
    eng.condition_shot_full(shots[1])
    eng.condition_into(shots[1], external)
    np.testing.assert_array_equal(external, quiet)
    p, w, _ = eng.condition_shot_weights(shots[1])
    np.testing.assert_array_equal(p, quiet)
    np.testing.assert_array_equal(w, eng.quiet_weights)


@pytest.mark.parametrize(
    "opts", [dict(weight=np.inf), dict(damping=np.nan), dict(dirty_tol=-1.0), dict(beta_cal=np.nan)]
)
def test_invalid_engine_parameters(opts):
    with pytest.raises(ValueError):
        tiny_engine(**opts)


def test_invalid_tables_and_nonfinite_priors():
    from bsd import ErasureEngine, recompute_priors

    i = lambda *v: np.array(v, np.int32)
    p = np.array([0.5])
    with pytest.raises(ValueError):
        recompute_priors(i(-1), p, i(0, 1), i(0), p)
    with pytest.raises(ValueError):
        ErasureEngine(1, 1, 0, i(2), i(-1), i(-1), i(-1), p)
    with pytest.raises(ValueError):
        tiny_engine().export_from_llr(np.array([np.nan, 1.0]))


def test_into_rejects_readonly_and_overlapping_outputs():
    eng = tiny_engine()
    out = eng.quiet
    syn = np.array([1], dtype=np.uint8)
    out.flags.writeable = False
    with pytest.raises(ValueError):
        eng.condition_into(syn, out)
    out.flags.writeable = True
    with pytest.raises(ValueError):
        eng.condition_into(out.view(np.uint8)[:1], out)


def test_erasure_duplicate_generators_marginalize_and_undo():
    from bsd import BSDErasureConditioner

    # MZ sees Z and I identically, and X and Y identically.
    circ = stim.Circuit(
        "R 0\nHERALDED_ERASE(0.1) 0\nDETECTOR rec[-1]\n"
        "X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    cond = BSDErasureConditioner(circ)
    fired = np.array([1, 0], np.uint8)
    assert cond.choices_for_shot(fired) == (((0, 0, 0.5), (1, 1, 0.5)),)
    _, p, _, extras = cond.condition_shot(fired)
    np.testing.assert_array_equal(p, [0.5])
    assert not extras
    _, p, _, extras = cond.condition_shot(np.zeros_like(fired))
    np.testing.assert_allclose(p, [0.1])
    assert not extras


def test_deterministic_and_unbiased_input_columns():
    from scipy.sparse import csc_matrix
    from bsd import preprocess_dem_factors

    D = csc_matrix([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    L = csc_matrix([[1, 1, 1]], dtype=np.uint8)
    factors = preprocess_dem_factors(D, L, np.array([0.0, 0.5, 1.0]))
    np.testing.assert_array_equal(factors.p, [0.5])
    np.testing.assert_array_equal(factors.s_off, [0, 1])
    np.testing.assert_array_equal(factors.l_off, [1])
    with pytest.raises(ValueError):
        preprocess_dem_factors(D, L, np.array([0.0, 0.5, np.nan]))


def test_erasure_four_distinct_responses():
    from bsd import extract_erasure_channel

    bell = stim.Circuit("""R 0 1
        H 0
        CX 0 1
        HERALDED_ERASE(0.1) 0
        DETECTOR rec[-1]
        CX 0 1
        H 0
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]""")
    assert extract_erasure_channel(bell).choices == (tuple((d, 0, 0.25) for d in range(4)),)
    with pytest.raises(ValueError, match="conditional offset"):
        extract_erasure_channel(bell + stim.Circuit("CX rec[-3] 1"))


def test_duplicate_and_zero_matrix_entries_cancel_without_mutating_input():
    from scipy.sparse import csc_matrix
    from bsd import preprocess_dem_factors

    D = csc_matrix(([1, 1, 0, 1], [0, 0, 1, 1], [0, 3, 4]), shape=(2, 2))
    L = csc_matrix([[1, 0]], dtype=np.uint8)
    factors = preprocess_dem_factors(D, L, np.array([0.5, 0.2]))
    assert D.nnz == 4
    np.testing.assert_array_equal(factors.active, [1])
    assert factors.Z_0 == {0: 0.5, 1: 0.5}


@pytest.mark.parametrize(
    "ptr,by_col,bridge_z",
    [
        ([1, 1], [0], [0]),
        ([0, -1], [0], [0]),
        ([0, 1], [-1], [0]),
        ([0, 1], [0], [1]),
        ([0, 2], [0, 0], [0, 0]),
    ],
)
def test_constructor_rejects_inconsistent_bridge_tables(ptr, by_col, bridge_z):
    from bsd import CavityEngine

    def idx(seq):
        return np.array(seq, np.int32)

    n = len(by_col)
    with pytest.raises(ValueError):
        CavityEngine(
            1,
            1,
            1,
            idx([0, 1]),
            idx([0]),
            np.array([1.0]),
            np.array([0.1]),
            np.array([0.0]),
            idx([0] * n),
            idx(bridge_z),
            np.full(n, 0.1),
            idx(ptr),
            idx(by_col),
        )


def test_bethe_scorer_rejects_gf2_infeasible_clamped_candidate():
    from bsd import DecodeResult

    dem = stim.DetectorErrorModel(
        "\n".join(
            [
                "error(0.01) D0 D1",
                "error(0.001) D2",
                "error(0.001) D3",
                "error(0.001) D4",
                "error(0.001) D5",
                "error(0.001) D6",
                "error(0.1) D1 D2 D3 D4 D5 D6 L0",
            ]
        )
    )
    dec = BSDBPOSD(None, dem, reciprocal=True, sector_map=((1, 2, 3, 4, 5, 6), (0,), ()))
    sx = np.array([1], dtype=np.uint8)
    s_feas, s_imp = dec.conditioner.joint_scorer.score_candidates(sx, [0, 1, 2, 3, 4, 5], [6])
    assert np.isfinite(s_feas)
    assert s_imp == -np.inf
    rec = dec.decode_shot.__self__
    imp_res = DecodeResult(pred_obs=np.array([1], dtype=np.uint8))
    feas_res = DecodeResult(pred_obs=np.array([0], dtype=np.uint8))
    chosen = rec.arbitrate(sx, imp_res, feas_res, [6], [0, 1, 2, 3, 4, 5])
    np.testing.assert_array_equal(chosen.pred_obs, [0])
    chosen_rev = rec.arbitrate(sx, feas_res, imp_res, [0, 1, 2, 3, 4, 5], [6])
    np.testing.assert_array_equal(chosen_rev.pred_obs, [0])


def test_reciprocal_second_solve_runtime_error_retains_valid_unary_baseline():
    dem = stim.DetectorErrorModel(
        "\n".join(
            [
                "error(0.1) D0 D2 L0",
                "error(0.1) D0 D1 D3",
                "error(0.1) D1",
                "error(0.3333333333333333) D2",
                "error(0.0005002501250625312) D3",
            ]
        )
    )
    dec = BSDTesseract(
        None,
        dem,
        reciprocal=True,
        recip_gate_llr=0.0,
        sector_map=((2, 3), (0, 1), ()),
        damping=0,
        dirty_tol=0,
    )
    rec = dec.decode_shot.__self__
    orig_solve = rec.solve
    calls = []

    def flaky_solve(sz, priors):
        calls.append(len(calls))
        if len(calls) == 2:
            raise RuntimeError("injected second-solve failure")
        return orig_solve(sz, priors)

    rec.solve = flaky_solve
    res = dec.decode_shot(np.array([1, 0, 0, 1], dtype=np.uint8))
    assert res.status == Status.OK_VALID
    np.testing.assert_array_equal(res.pred_obs, [1])
    assert res.diagnostic["second_status"] == "RUNTIME_ERROR"
    assert len(calls) == 2


def test_reciprocal_high_priors_and_duplicate_correction_columns():
    from bsd import DecodeResult

    model = stim.DetectorErrorModel("error(0.12) D0 D2 L0\nerror(0.21) D1 D2")
    dec = BSDBPOSD(None, model, reciprocal=True, sector_map=((0, 1), (2,), ()))
    rec = dec.decode_shot.__self__
    priors = np.array([0.9, 0.8])
    syndrome = np.array([1, 1], np.uint8)
    result, cols = rec.solve(syndrome, priors)
    np.testing.assert_array_equal(result.pred_obs, [1])
    np.testing.assert_array_equal(cols, [0, 1])
    np.testing.assert_array_equal(priors, [0.9, 0.8])
    np.testing.assert_array_equal(syndrome, [1, 1])

    # Repeated indices cancel before undoing the high-probability gauge.
    a = dec.graph.z_labels.index((1, 1))
    b = dec.graph.z_labels.index((2, 0))
    result, cols = rec.finish(np.array([0, 1], np.uint8), [a, b, a], [a], DecodeResult())
    assert cols == sorted([a, b])
    np.testing.assert_array_equal(result.pred_obs, [1])


def test_reciprocal_double_spend_same_footprint_oracle():
    """Check the two-pass choice against the 6.64-to-1 shared-footprint likelihood ratio."""
    model = stim.DetectorErrorModel("""
        error(0.01) D0 D1
        error(0.01) D0 D2
        error(0.01) D0
        error(0.0001) D1
        error(0.0001) D2
        error(0.002) D1 D2 L0
    """)
    smap = ((1, 2), (0,), ())
    row = np.array([1, 1, 1], dtype=np.uint8)
    unary = BSDTesseract(None, model, sector_map=smap, damping=0, dirty_tol=0)
    np.testing.assert_array_equal(unary.decode_shot(row).pred_obs, [0])
    for gate in (0.0, 0.75):
        recip = BSDTesseract(
            None, model, sector_map=smap, damping=0, dirty_tol=0, reciprocal=True, recip_gate_llr=gate
        )
        res = recip.decode_shot(row)
        assert res.status == Status.OK_VALID
        np.testing.assert_array_equal(res.pred_obs, [1])
        assert res.diagnostic["arbitration_ns"] > 0


def test_two_pass_bsd2p_flag_and_echo_cancelled_shift():
    """Verify two_pass=True (BSD-2P) alias, witness-promoted conflict gate, and echo-cancelled propose_turbo."""
    from bsd import BSD2PDecoder

    # 1. Fig. 1(c) right 444:1 tree: propose_turbo shifts (0.90, 0.10) -> (~0.0045, ~0.181)
    model_asym = stim.DetectorErrorModel("""
        error(0.1) D0 D2 L0
        error(0.1) D0 D1 D3
        error(0.1) D1
        error(0.3333333333333333) D2
        error(0.0005002501250625312) D3
    """)
    dec_a = BSDTesseract(
        None, model_asym, two_pass=True, sector_map=((2, 3), (0, 1), ()), damping=0, dirty_tol=0
    )
    rec_a = dec_a.decode_shot.__self__
    assert isinstance(rec_a, BSD2PDecoder)
    assert dec_a.conditioner.recip_z_iters == 10 and dec_a.conditioner.recip_x_iters == 10

    row_a = np.array([1, 0, 0, 1], dtype=np.uint8)
    sx_a, sz_a = row_a[:2], row_a[2:]
    p1_a = dec_a.conditioner._p_buf.copy()
    dec_a.conditioner._engine.condition_into(sx_a, p1_a, False)
    assert p1_a[0] == pytest.approx(0.9, abs=1e-12)
    assert p1_a[1] == pytest.approx(0.1 + 0.8 * 0.0005002501250625312, abs=1e-12)
    p2_a = dec_a.conditioner.reciprocal_engine.propose_turbo(sx_a, sz_a, p1_a)
    assert p2_a[0] < 0.01 and p2_a[1] > 0.15
    alt_a, _ = rec_a.solve(sz_a, p2_a)
    np.testing.assert_array_equal(alt_a.pred_obs, [0])
    np.testing.assert_array_equal(dec_a.decode_shot(row_a).pred_obs, [0])

    # 2. Symmetric 6.64:1 same-footprint oracle: propose_turbo suppresses both bridges below 0.01
    model_sym = stim.DetectorErrorModel("""
        error(0.01) D0 D1
        error(0.01) D0 D2
        error(0.01) D0
        error(0.0001) D1
        error(0.0001) D2
        error(0.002) D1 D2 L0
    """)
    dec_s = make_decoder(
        "tesseract", None, model_sym, two_pass=True, sector_map=((1, 2), (0,), ()), damping=0, dirty_tol=0
    )
    rec_s = dec_s.decode_shot.__self__
    row_s = np.array([1, 1, 1], dtype=np.uint8)
    sx_s, sz_s = row_s[:1], row_s[1:]
    p1_s = dec_s.conditioner._p_buf.copy()
    dec_s.conditioner._engine.condition_into(sx_s, p1_s, False)
    assert rec_s._has_x_conflict([0, 1], p1_s)
    assert not rec_s._has_x_conflict([0, 1], dec_s.conditioner.quiet_priors)
    p2_s = dec_s.conditioner.reciprocal_engine.propose_turbo(sx_s, sz_s, p1_s)
    assert p2_s[0] < 0.01 and p2_s[1] < 0.01
    np.testing.assert_array_equal(dec_s.decode_shot(row_s).pred_obs, [1])


def test_condition_into_distinct_buffers_no_cross_shot_aliasing():
    """Verify condition_into(..., reset_full=False) across distinct caller buffers never leaks prior-shot entries."""
    model = stim.DetectorErrorModel("""
        error(0.1) D0 D3 L0
        error(0.1) D0
        error(0.1) D1 D4
        error(0.1) D1
        error(0.1) D2 D5
        error(0.1) D2
    """)
    dec = BSDMWPM(None, model, sector_map=((3, 4, 5), (0, 1, 2), ()), damping=0.0, dirty_tol=0.0)
    cond = dec.conditioner
    eng = cond._engine
    quiet = cond.quiet_priors

    # Shot A: shared-buffer update on footprint 0 via decode_shot with s_Z=0, s_X=(1,0,0)
    dec.decode_shot(np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8))

    # Shot B & Shot C: caller-allocated buffers with reset_full=False
    sx_b = np.array([0, 1, 0], dtype=np.uint8)
    p_b = quiet.copy()
    eng.condition_into(sx_b, p_b, False)

    sx_c = np.array([0, 0, 1], dtype=np.uint8)
    p_c = cond._p_buf.copy()
    eng.condition_into(sx_c, p_c, False)

    p_ref = quiet.copy()
    eng.condition_into(sx_c, p_ref, True)
    np.testing.assert_allclose(p_c, p_ref, atol=1e-15, rtol=0.0)


def _reg_model():
    return stim.DetectorErrorModel("""
        error(0.1) D0 D3 L0
        error(0.1) D0
        error(0.1) D1 D4
        error(0.1) D1
        error(0.1) D2 D5
        error(0.1) D2
    """)


@pytest.mark.parametrize("strength", [0.0, -0.5, float("nan"), float("inf")])
def test_reg_strength_rejects_nonpositive_or_nonfinite(strength):
    with pytest.raises(ValueError, match="reg_strength"):
        BSDMWPM(None, _reg_model(), sector_map=((3, 4, 5), (0, 1, 2), ()), reg_strength=strength)


def test_reg_strength_scales_only_raised_dirty_probabilities():
    """reg_strength multiplies the conditioned probabilities the witness raises, kept at least at quiet."""
    kwargs = dict(sector_map=((3, 4, 5), (0, 1, 2), ()), damping=0.0, dirty_tol=0.0)
    plain = BSDMWPM(None, _reg_model(), **kwargs)
    reg = BSDMWPM(None, _reg_model(), reg_strength=0.5, **kwargs)
    quiet = np.clip(plain.conditioner.quiet_priors, 1e-15, 1.0 - 1e-15)
    for shot in ([1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], [0, 1, 1, 1, 0, 0]):
        cond = plain.conditioner.condition_shot(np.array(shot, dtype=np.uint8))
        idx = cond.dirty_indices.astype(np.int64)
        p_dyn = np.clip(cond.p_dyn_dirty, 1e-15, 1.0 - 1e-15)
        np.testing.assert_array_equal(plain._regularized(idx, cond.p_dyn_dirty), p_dyn)
        got = reg._regularized(idx, cond.p_dyn_dirty)
        raised = p_dyn > quiet[idx]
        np.testing.assert_allclose(got[raised], np.maximum(quiet[idx][raised], 0.5 * p_dyn[raised]))
        np.testing.assert_array_equal(got[~raised], p_dyn[~raised])
        assert reg.decode_shot(np.array(shot, dtype=np.uint8)).status == Status.OK_VALID


def test_reg_strength_one_matches_default_predictions():
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=3, after_clifford_depolarization=0.01
    )
    dem = circuit.detector_error_model(decompose_errors=True)
    shots = circuit.compile_detector_sampler(seed=7).sample(300)
    plain, reg = BSDMWPM(circuit, dem), BSDMWPM(circuit, dem, reg_strength=1.0)
    for shot in shots:
        a, b = plain.decode_shot(shot), reg.decode_shot(shot)
        assert a.status == b.status
        if a.pred_obs is not None:
            np.testing.assert_array_equal(a.pred_obs, b.pred_obs)
