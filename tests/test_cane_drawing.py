"""Physics, solver, and algebraic parity tests for ambient cane drawing."""

from __future__ import annotations

import threading
from dataclasses import replace

import numpy as np
import pytest

from src.materials import MaterialSet
from src.models import (
    CaneDrawInputs,
    CaneSweepInputs,
    ChannelTopBC,
    InputError,
    RingSpec,
    SimulationInputs,
    SimulationStatus,
    grams_to_newtons,
    mm_per_min_to_m_per_s,
)
from src.physics import (
    CapillaryModel,
    core_channel_conductance_factor,
    hanging_cane_exit_gauge_pressure,
    solve_capillaries_top_blocked,
    solve_capillary,
    solve_core_top_blocked,
    sutherland_air_viscosity,
    tangent_annulus_conductance_factor,
)
from src.scaling import (
    StackGeometry,
    cane_to_stack,
    get_scaling_presets,
    stack_to_cane,
)
from src.solvers import (
    compute_cane_scaling_profiles,
    run_cane_draw,
    run_cane_sweep,
    solve_initial_tension,
)


def _stack_sim_inputs(
    preset_index: int = 0,
    *,
    s_stack_seed: float = 5.0,
    tension_g: float = 84.0,
    w0_mm_min: float = 4.0,
    gamma_expr: str | None = None,
) -> tuple[SimulationInputs, StackGeometry]:
    preset = get_scaling_presets()[preset_index]
    nb = len(preset.cane.d_c)
    stack = cane_to_stack(
        preset.cane,
        S_ie_st=1.0,
        S_ce_st=(1.0,) * nb,
        S_stack=s_stack_seed,
    )
    ring_kw = {"gamma_expr": gamma_expr} if gamma_expr is not None else {}
    rings = tuple(
        RingSpec(Rc0=D / 2.0, rc0=d / 2.0, **ring_kw)
        for D, d in zip(stack.Delta_st, stack.d_st, strict=True)
    )
    extra = {"gamma_expr": gamma_expr} if gamma_expr is not None else {}
    inp = SimulationInputs(
        r0=stack.ID_stack / 2.0,
        R0=stack.OD_stack / 2.0,
        rings=rings,
        n_capillaries=stack.n_cap,
        w0=mm_per_min_to_m_per_s(w0_mm_min),
        tension=grams_to_newtons(tension_g),
        Pcore=0.0,
        Pcap=(0.0,) * nb,
        **extra,
    )
    return inp, stack


def test_cane_draw_zero_surface_tension_analytical_limit() -> None:
    """With gamma -> 0+ and ambient pressure, S_ie_st = S_ce_st = 1.0."""
    inp, stack = _stack_sim_inputs(1, gamma_expr="1e-12")
    res = run_cane_draw(inp, CaneDrawInputs(S_stack_target=5.0))
    assert res.ok
    assert np.isclose(res.S_stack, 5.0, rtol=1e-6)
    assert np.isclose(res.S_ie_st, 1.0, rtol=1e-6)
    assert len(res.S_ce_st) == 2
    for s_ce in res.S_ce_st:
        assert np.isclose(s_ce, 1.0, rtol=1e-6)
    assert np.isclose(res.OD_c, stack.OD_stack / 5.0, rtol=1e-6)
    assert np.isclose(res.ID_c, stack.ID_stack / 5.0, rtol=1e-6)
    for idx, d_st in enumerate(stack.d_st):
        assert np.isclose(res.d_c[idx], d_st / 5.0, rtol=1e-6)


@pytest.mark.parametrize("preset_idx", [0, 1, 2])
def test_cane_draw_silica_and_stack_to_cane_parity(preset_idx: int) -> None:
    """Realistic 1/2/3-ring silica draws match stack_to_cane algebraically."""
    inp, stack = _stack_sim_inputs(preset_idx)
    res = run_cane_draw(inp, CaneDrawInputs(S_stack_target=5.0))
    assert res.ok
    assert res.result is not None
    assert abs(res.S_stack - 5.0) / 5.0 <= 1e-4
    assert 0.0 < res.S_ie_st < 1.0
    assert len(res.S_ce_st) == inp.nb_nested
    for s_ce in res.S_ce_st:
        assert 0.0 < s_ce < 1.0
    if inp.nb_nested >= 2:
        # Inner ring has smaller radius & wall, so surface tension collapses it more.
        assert res.S_ce_st[1] < res.S_ce_st[0]

    # Axial profile extractor agrees at z=L and conserves silica area flux.
    s_st_z, s_ie_z, s_ce_z = compute_cane_scaling_profiles(res.result)
    assert s_st_z[-1] == pytest.approx(res.S_stack, rel=1e-12)
    assert s_ie_z[-1] == pytest.approx(res.S_ie_st, rel=1e-12)
    for i, arr in enumerate(s_ce_z):
        assert arr[-1] == pytest.approx(res.S_ce_st[i], rel=1e-12)
    assert (res.OD_c**2 - res.ID_c**2) * res.S_stack**2 == pytest.approx(
        stack.OD_stack**2 - stack.ID_stack**2, rel=1e-6
    )

    # Exact parity with src.scaling.stack_to_cane using simulated factors.
    drawn_stack = replace(
        stack,
        S_stack=res.S_stack,
        S_ie_st=res.S_ie_st,
        S_ce_st=res.S_ce_st,
    )
    cane_alg = stack_to_cane(drawn_stack)
    assert res.OD_c == pytest.approx(cane_alg.OD_c, rel=1e-6)
    assert res.D_core_c == pytest.approx(cane_alg.D_core_c, rel=1e-6)
    assert cane_alg.n_cap == stack.n_cap
    for i in range(inp.nb_nested):
        assert res.d_c[i] == pytest.approx(cane_alg.d_c[i], rel=1e-6)
        assert res.t_c[i] == pytest.approx(cane_alg.t_c[i], rel=1e-6)


def test_cane_draw_hard_locks_ambient_pressures() -> None:
    """Even if caller supplies non-zero pressures, solver locks P=0 Pa."""
    inp, _ = _stack_sim_inputs(0)
    non_ambient = inp.with_process(Pcore=2500.0, Pcap=(8000.0,))
    res = run_cane_draw(non_ambient, CaneDrawInputs(S_stack_target=5.0))
    assert res.ok
    assert res.result is not None
    assert res.result.inputs.Pcore == 0.0
    assert res.result.inputs.Pcap == (0.0,)


def test_cane_draw_structure_and_tension_sensitivity() -> None:
    """Lower tension or thicker stack tube increases surface-tension collapse."""
    inp_low, _ = _stack_sim_inputs(0, tension_g=40.0)
    inp_high, _ = _stack_sim_inputs(0, tension_g=200.0)
    res_low = run_cane_draw(inp_low, CaneDrawInputs(S_stack_target=5.0))
    res_high = run_cane_draw(inp_high, CaneDrawInputs(S_stack_target=5.0))
    assert res_low.ok and res_high.ok
    # Higher draw tension reduces Tmax*, lowering collapse (higher S_ce_st).
    assert res_high.Tmax_C < res_low.Tmax_C
    assert res_high.S_ce_st[0] > res_low.S_ce_st[0]

    # Thicker stack tube requires more draw force -> higher Tmax* -> more collapse.
    inp_thin, _ = _stack_sim_inputs(0, tension_g=84.0)
    inp_thick = replace(inp_thin, R0=inp_thin.R0 * 1.25)
    res_thin = run_cane_draw(inp_thin, CaneDrawInputs(S_stack_target=5.0))
    res_thick = run_cane_draw(inp_thick, CaneDrawInputs(S_stack_target=5.0))
    assert res_thin.ok and res_thick.ok
    assert res_thick.S_ce_st[0] < res_thin.S_ce_st[0]


def test_cane_sweep_s_stack_and_tension() -> None:
    """1D sweeps over S_stack and tension produce smooth physical trends."""
    inp, _ = _stack_sim_inputs(0)
    cfg = CaneDrawInputs(S_stack_target=5.0)
    sw_s = run_cane_sweep(
        inp,
        cfg,
        CaneSweepInputs(parameter="S_stack", start=3.0, stop=6.0, n_points=3),
    )
    assert sw_s.ok
    assert np.all(np.isfinite(sw_s.Tmax_C))
    assert np.all(np.isfinite(sw_s.S_ce_st[0]))
    # Larger S_stack requires hotter furnace and induces stronger shrinkage.
    assert sw_s.Tmax_C[-1] > sw_s.Tmax_C[0]
    assert sw_s.S_ce_st[0][-1] < sw_s.S_ce_st[0][0]

    sw_t = run_cane_sweep(
        inp,
        cfg,
        CaneSweepInputs(
            parameter="tension",
            start=grams_to_newtons(50.0),
            stop=grams_to_newtons(150.0),
            n_points=3,
        ),
    )
    assert sw_t.ok
    assert sw_t.Tmax_C[-1] < sw_t.Tmax_C[0]
    assert sw_t.S_ce_st[0][-1] > sw_t.S_ce_st[0][0]


def test_cane_draw_infeasible_cancellation_and_validation() -> None:
    """Unreachable windows return INFEASIBLE advice; cancel/invalid safe."""
    inp, _ = _stack_sim_inputs(0)
    too_cold = run_cane_draw(
        inp, CaneDrawInputs(S_stack_target=5.0, Tmax_min_C=1200.0, Tmax_max_C=1500.0)
    )
    assert too_cold.status == SimulationStatus.INFEASIBLE
    assert "Tmax max" in too_cold.advice

    too_hot = run_cane_draw(
        inp, CaneDrawInputs(S_stack_target=5.0, Tmax_min_C=2000.0, Tmax_max_C=2200.0)
    )
    assert too_hot.status == SimulationStatus.INFEASIBLE
    assert "Tmax min" in too_hot.advice

    ev = threading.Event()
    ev.set()
    cancelled = run_cane_draw(inp, CaneDrawInputs(), cancel_event=ev)
    assert cancelled.status == SimulationStatus.CANCELLED

    sw_cancel = run_cane_sweep(
        inp,
        CaneDrawInputs(),
        CaneSweepInputs(parameter="S_stack", start=3.0, stop=6.0, n_points=3),
        cancel_event=ev,
    )
    assert sw_cancel.status == SimulationStatus.CANCELLED

    with pytest.raises(InputError):
        CaneDrawInputs(S_stack_target=1.0).validate()
    with pytest.raises(InputError):
        CaneDrawInputs(Tmax_min_C=1900.0, Tmax_max_C=1800.0).validate()
    with pytest.raises(InputError):
        CaneDrawInputs(L_cane=-0.5).validate()
    with pytest.raises(InputError):
        CaneDrawInputs(core_bc="open").validate()  # type: ignore[arg-type]
    with pytest.raises(InputError):
        CaneDrawInputs(cap_bc="bad").validate()  # type: ignore[arg-type]
    with pytest.raises(InputError):
        CaneSweepInputs(parameter="bad", start=1.0, stop=2.0, n_points=3).validate()

    bad_res = run_cane_draw(inp, CaneDrawInputs(S_stack_target=0.5))
    assert bad_res.status == SimulationStatus.INPUT_ERROR


def test_conductance_analytical_anchors() -> None:
    """Closed-form analytical limits for tangent annulus, core, and exit BC."""
    assert tangent_annulus_conductance_factor(0.0) == 1.0
    assert tangent_annulus_conductance_factor(1.0) == 0.0

    # Narrow-gap exact limit: phi_tangent / phi_concentric -> 2.5, leading (10/3) d^3.
    k_narrow = 0.9999
    delta = 1.0 - k_narrow
    phi_t = tangent_annulus_conductance_factor(k_narrow)
    phi_c = 1.0 - k_narrow**4 - (1.0 - k_narrow**2) ** 2 / np.log(1.0 / k_narrow)
    assert np.isclose(phi_t / phi_c, 2.5, rtol=1e-3)
    assert np.isclose(phi_t, (10.0 / 3.0) * delta**3, rtol=1e-4)

    # Piercy-Hooper-Winny bipolar eccentric-annulus series at k = 0.5, eps -> 1.
    k = 0.5
    eps = 0.99999
    e = eps * (1.0 - k)
    f = (1.0 - k**2 + e**2) / (2.0 * e)
    m = np.sqrt(f**2 - 1.0)
    alpha = np.arccosh((1.0 - k**2 - e**2) / (2.0 * k * e))
    beta = np.arccosh(f)
    n_idx = np.arange(1, 3000)
    series = np.sum(
        n_idx
        * np.exp(-n_idx * (alpha + beta))
        / np.sinh(n_idx * (alpha - beta))
    )
    phi_phw = (
        1.0
        - k**4
        - 4.0 * e**2 * m**2 / (alpha - beta)
        - 8.0 * e**2 * m**2 * series
    )
    assert np.isclose(tangent_annulus_conductance_factor(k), phi_phw, rtol=1e-4)

    # Core channel reduces identically to circular pipe at Rc1 = 0.
    r_val = 0.011
    a_free, r_eff4 = core_channel_conductance_factor(r_val, 0.0, 8)
    assert np.isclose(a_free, np.pi * r_val**2, rtol=1e-12)
    assert np.isclose(r_eff4, r_val**4, rtol=1e-12)

    # Strictly positive conductance even when n_cap = 2 touches at center.
    a_touch, r_eff4_touch = core_channel_conductance_factor(r_val, 0.5 * r_val, 2)
    assert a_touch > 0.0
    assert r_eff4_touch > 0.0

    # Sutherland viscosity sanity and exit BC zero limits.
    assert 1.7e-5 < sutherland_air_viscosity(293.15) < 1.9e-5
    assert sutherland_air_viscosity(2000.0) > sutherland_air_viscosity(293.15)
    assert hanging_cane_exit_gauge_pressure(1e-7, 1e8, 1e-6, 0.05, 0.0) == 0.0
    assert hanging_cane_exit_gauge_pressure(1e-7, 0.0, 1e-6, 0.05, 5.0) == 0.0


def test_top_blocked_inviscid_gas_limit() -> None:
    """With mu_gas_scale = 0, top-blocked BVP recovers exact open-top P = 0."""
    inp, _ = _stack_sim_inputs(1)  # 2-ring NANF stack
    res_open = run_cane_draw(inp, CaneDrawInputs(S_stack_target=5.0))
    assert res_open.ok and res_open.result is not None
    proc = inp.with_process(Tmax_C=res_open.Tmax_C, Pcore=0.0, Pcap=(0.0, 0.0))
    materials = MaterialSet.build(proc)
    tens = solve_initial_tension(proc, materials, rtol=1e-9, xtol=1e-12)
    assert tens.run is not None and tens.run.ok

    # Core BVP inviscid limit
    core_run = solve_core_top_blocked(
        tens.run,
        proc,
        lambda z: np.full_like(np.asarray(z, dtype=float), proc.rings[0].Rc0),
        L_cane=2.0,
        mu_gas_scale=0.0,
    )
    assert core_run.ok
    assert abs(core_run.P_core_0) < 1e-8
    assert abs(core_run.P_core_L) < 1e-8

    # Coupled 2-ring capillary BVP inviscid limit matches CapillaryModel (P=0).
    bvp_run = solve_capillaries_top_blocked(
        tens.run,
        proc,
        materials,
        L_cane=2.0,
        p_scales=(500.0, 1500.0),
        mu_gas_scale=0.0,
    )
    assert bvp_run.ok
    for i in range(2):
        assert abs(bvp_run.P_cap_0[i]) < 1e-6
        assert abs(bvp_run.P_cap_L[i]) < 1e-6
        cap_ref = solve_capillary(
            CapillaryModel(
                proc, materials, i, 0.0, tens.run.traj, tens.run.z_stop
            ),
            rtol=1e-9,
        )
        assert np.isclose(bvp_run.capillary_runs[i].uc_end, cap_ref.uc_end, rtol=1e-5)


@pytest.mark.parametrize("preset_idx", [0, 1, 2])
def test_cane_draw_both_sealed_exact_fixed_points(preset_idx: int) -> None:
    """BOTH_SEALED yields exact S_ie = 1 and/or S_ce = 1 with ordered pressures."""
    inp, stack = _stack_sim_inputs(preset_idx)
    res_both = run_cane_draw(
        inp,
        CaneDrawInputs(
            S_stack_target=5.0,
            core_bc=ChannelTopBC.BOTH_SEALED,
            cap_bc=ChannelTopBC.BOTH_SEALED,
        ),
        dz=1e-4,
    )
    assert res_both.ok and res_both.result is not None
    assert res_both.result.finite()
    assert np.isclose(res_both.S_stack, 5.0, rtol=1e-4)
    assert np.isclose(res_both.S_ie_st, 1.0, rtol=1e-6)
    assert res_both.P_core_0 > 0.0
    assert np.isclose(res_both.P_core_0, res_both.P_core_L, rtol=1e-12)
    prev_p = res_both.P_core_0
    for i in range(inp.nb_nested):
        assert np.isclose(res_both.S_ce_st[i], 1.0, rtol=1e-6)
        assert res_both.P_cap_0[i] > prev_p
        prev_p = res_both.P_cap_0[i]
    # Exact geometric scaling parity when both core & caps are sealed.
    assert np.isclose(res_both.OD_c, stack.OD_stack / res_both.S_stack, rtol=1e-5)
    assert np.isclose(res_both.ID_c, stack.ID_stack / res_both.S_stack, rtol=1e-5)

    # Core OPEN + Caps BOTH_SEALED -> P_core == 0, S_ie < 1, S_ce == 1.
    res_caps_only = run_cane_draw(
        inp,
        CaneDrawInputs(
            S_stack_target=5.0,
            core_bc=ChannelTopBC.OPEN,
            cap_bc=ChannelTopBC.BOTH_SEALED,
        ),
        dz=1e-4,
    )
    assert res_caps_only.ok
    assert res_caps_only.P_core_0 == 0.0
    assert res_caps_only.S_ie_st < 1.0
    for i in range(inp.nb_nested):
        assert np.isclose(res_caps_only.S_ce_st[i], 1.0, rtol=1e-6)


def test_cane_draw_all_nine_bc_combinations_and_l_cane_monotonicity() -> None:
    """All 9 (core_bc, cap_bc) combos converge; L_cane lifts S_ce toward 1."""
    inp1, stack1 = _stack_sim_inputs(0)
    results_1 = {}
    warm_1: float | None = None
    for core_bc in ChannelTopBC:
        for cap_bc in ChannelTopBC:
            res = run_cane_draw(
                inp1,
                CaneDrawInputs(
                    S_stack_target=5.0,
                    core_bc=core_bc,
                    cap_bc=cap_bc,
                    L_cane=1.0,
                ),
                dz=1e-4,
                warm_Tmax_C=warm_1,
            )
            assert res.ok, f"Failed for ({core_bc}, {cap_bc}): {res.message}"
            if warm_1 is None:
                warm_1 = res.Tmax_C
            assert res.result is not None and res.result.finite()
            assert res.result.P_core_z is not None
            assert len(res.result.P_core_z) == len(res.result.z)
            assert len(res.result.P_cap_z) == 1
            assert len(res.result.P_cap_z[0]) == len(res.result.z)
            results_1[(core_bc, cap_bc)] = res

    # Sealing ONLY core while leaving caps open compresses ring 1 further.
    assert (
        results_1[(ChannelTopBC.BOTH_SEALED, ChannelTopBC.OPEN)].S_ce_st[0]
        < results_1[(ChannelTopBC.OPEN, ChannelTopBC.OPEN)].S_ce_st[0]
    )
    assert np.isclose(
        results_1[(ChannelTopBC.BOTH_SEALED, ChannelTopBC.OPEN)].S_ie_st,
        1.0,
        rtol=1e-6,
    )
    assert (
        results_1[(ChannelTopBC.TOP_BLOCKED, ChannelTopBC.TOP_BLOCKED)].P_core_0
        > 0.0
    )

    # Algebraic stack_to_cane parity holds in TOP_BLOCKED mode.
    res_tb = results_1[(ChannelTopBC.TOP_BLOCKED, ChannelTopBC.TOP_BLOCKED)]
    drawn_stack = replace(
        stack1,
        S_stack=res_tb.S_stack,
        S_ie_st=res_tb.S_ie_st,
        S_ce_st=res_tb.S_ce_st,
    )
    cane_alg = stack_to_cane(drawn_stack)
    assert np.isclose(res_tb.OD_c, cane_alg.OD_c, rtol=1e-6)
    assert np.isclose(res_tb.d_c[0], cane_alg.d_c[0], rtol=1e-6)
    assert np.isclose(res_tb.t_c[0], cane_alg.t_c[0], rtol=1e-6)

    # 2-ring monotone L_cane convergence: OPEN < L=0 < L=1 < L=5 < L=50 < SEALED.
    inp2, _ = _stack_sim_inputs(1)
    r_open = run_cane_draw(
        inp2, CaneDrawInputs(S_stack_target=5.0), dz=1e-4, warm_Tmax_C=warm_1
    )
    r_seal = run_cane_draw(
        inp2,
        CaneDrawInputs(
            S_stack_target=5.0,
            core_bc=ChannelTopBC.OPEN,
            cap_bc=ChannelTopBC.BOTH_SEALED,
        ),
        dz=1e-4,
        warm_Tmax_C=r_open.Tmax_C,
    )
    prev_p0 = [0.0, 0.0]
    prev_sce = list(r_open.S_ce_st)
    for L_c in (0.0, 1.0, 5.0, 50.0):
        r_blk = run_cane_draw(
            inp2,
            CaneDrawInputs(
                S_stack_target=5.0,
                core_bc=ChannelTopBC.OPEN,
                cap_bc=ChannelTopBC.TOP_BLOCKED,
                L_cane=L_c,
            ),
            dz=1e-4,
            warm_Tmax_C=r_open.Tmax_C,
        )
        assert r_blk.ok
        for i in range(2):
            if L_c == 0.0:
                assert abs(r_blk.P_cap_L[i]) < 1e-6
            else:
                assert r_blk.P_cap_L[i] > 0.0
            assert r_blk.P_cap_0[i] > r_blk.P_cap_L[i]
            assert prev_p0[i] < r_blk.P_cap_0[i] < r_seal.P_cap_0[i]
            assert prev_sce[i] < r_blk.S_ce_st[i] < 1.0
            prev_p0[i] = r_blk.P_cap_0[i]
            prev_sce[i] = r_blk.S_ce_st[i]

    # 3-ring DNANF: TOP_BLOCKED & BOTH_SEALED core with TOP_BLOCKED capillaries.
    inp3, _ = _stack_sim_inputs(2)
    for c_bc in (ChannelTopBC.TOP_BLOCKED, ChannelTopBC.BOTH_SEALED):
        r3 = run_cane_draw(
            inp3,
            CaneDrawInputs(
                S_stack_target=5.0,
                core_bc=c_bc,
                cap_bc=ChannelTopBC.TOP_BLOCKED,
                L_cane=1.0,
            ),
            dz=1e-4,
            warm_Tmax_C=r_open.Tmax_C,
        )
        assert r3.ok and r3.result is not None and r3.result.finite()
        assert r3.P_core_0 > 0.0
        assert len(r3.P_cap_0) == 3
        assert all(
            p0 > pL >= 0.0
            for p0, pL in zip(r3.P_cap_0, r3.P_cap_L, strict=True)
        )
        assert all(0.0 < s < 1.0 for s in r3.S_ce_st)
