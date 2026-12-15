"""Physics, analytical-limit, and Two-Zone Non-Slender tests for cane drawing."""

from __future__ import annotations

import json
import math
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.materials import MaterialSet
from src.models import (
    CaneDrawInputs,
    CaneSweepInputs,
    InputError,
    RingSpec,
    SimulationInputs,
    SimulationStatus,
    grams_to_newtons,
    mm_per_min_to_m_per_s,
    mm_to_m,
)
from src.physics import (
    CapillaryModel,
    CoupledCaneModel,
    compute_schultz_davis_velocity_split,
    ellipse_perimeter_ramanujan,
    elliptical_wall_and_axes,
    silica_wall_ir_transmittance,
    solve_cane_coupled,
    solve_capillary,
    solve_ring_ellipticities,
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
    run_direct_simulation,
    solve_initial_tension,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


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
    """With gamma -> 0+, P=0, 1D mode yields exact S_ie_st = S_ce_st = 1.0."""
    inp, stack = _stack_sim_inputs(1, gamma_expr="1e-12")
    res = run_cane_draw(
        inp, CaneDrawInputs(S_stack_target=5.0, enable_3d_compensation=False)
    )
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


def test_cane_draw_1d_mode_matches_direct_simulation() -> None:
    """enable_3d_compensation=False reproduces 1st-order ambient HARF exactly."""
    inp, _ = _stack_sim_inputs(1)
    res = run_cane_draw(
        inp,
        CaneDrawInputs(S_stack_target=5.0, enable_3d_compensation=False),
        dz=1e-4,
    )
    assert res.ok and res.result is not None
    direct = run_direct_simulation(
        inp.with_process(Tmax_C=res.Tmax_C, Pcore=0.0, Pcap=(0.0, 0.0)),
        dz=1e-4,
    )
    assert direct.ok
    assert np.isclose(res.OD_c, 2.0 * direct.R[-1], rtol=1e-6)
    assert np.isclose(res.ID_c, 2.0 * direct.r[-1], rtol=1e-6)
    for i in range(2):
        assert np.isclose(res.d_c[i], 2.0 * direct.rc[i][-1], rtol=1e-6)
        assert np.isclose(res.t_c[i], direct.Rc[i][-1] - direct.rc[i][-1], rtol=1e-6)
        assert res.ellipticity[i] == pytest.approx(1.0)
        assert res.dT_cap_neck_K[i] == pytest.approx(0.0)


def test_two_zone_building_blocks_analytical_anchors() -> None:
    """Closed-form limits for IR transmittance, ellipse perimeter, split, & ovoids."""
    # Two-band silica transmittance
    assert np.isclose(
        silica_wall_ir_transmittance(0.0, R_fresnel=0.0), 1.0, rtol=1e-12
    )
    assert silica_wall_ir_transmittance(1e-3) < silica_wall_ir_transmittance(1e-4)
    arr_t = silica_wall_ir_transmittance(np.array([0.0, 1e-4, 1e-3]))
    assert arr_t.shape == (3,) and np.all(np.diff(arr_t) < 0.0)

    # Ramanujan ellipse perimeter and exact area-conserved wall at e = 1 & e > 1
    assert np.isclose(
        ellipse_perimeter_ramanujan(1.0, 1.0), 2.0 * math.pi, rtol=1e-12
    )
    a_in, b_in, t_ell, a_out, b_out = elliptical_wall_and_axes(
        0.25e-3, 0.22e-3, 1.0
    )
    assert np.isclose(t_ell, 0.03e-3, rtol=1e-12)
    assert np.isclose(a_in, b_in, rtol=1e-12)
    assert np.isclose(a_out - a_in, t_ell, rtol=1e-12)
    assert np.isclose(b_out - b_in, t_ell, rtol=1e-12)

    a2, b2, t2, _, _ = elliptical_wall_and_axes(0.25e-3, 0.22e-3, 1.4)
    assert a2 > b2
    assert np.isclose(a2 / b2, 1.4, rtol=1e-12)
    assert np.isclose(a2 * b2, 0.22e-3**2, rtol=1e-12)
    assert t2 < 0.03e-3
    p_mid = ellipse_perimeter_ramanujan(a2 + 0.5 * t2, b2 + 0.5 * t2)
    assert np.isclose(
        p_mid * t2, math.pi * (0.25e-3**2 - 0.22e-3**2), rtol=1e-6
    )

    # Slender limit of Schultz-Davis velocity split: constant R, w -> ratio == 1
    z = np.linspace(0.0, 0.1, 101)
    R = np.full_like(z, 0.01)
    r = np.full_like(z, 0.008)
    w = np.full_like(z, 1e-3)
    zeros = np.zeros_like(z)
    ratios = compute_schultz_davis_velocity_split(
        z, R, r, w, zeros, zeros, [np.full_like(z, 0.002)], [np.full_like(z, 0.0018)]
    )
    assert np.allclose(ratios[0], 1.0, rtol=1e-12)

    # Zero-squeezing ellipticity limit: c_squeeze = 0 -> e(z) == 1.0 identically
    inp, _ = _stack_sim_inputs(0)
    mats = MaterialSet.build(inp)
    ells = solve_ring_ellipticities(
        z,
        R,
        r,
        np.full_like(z, -0.3),
        [np.full_like(z, 0.002)],
        [np.full_like(z, 0.0018)],
        [w],
        [np.full_like(z, 2100.0)],
        mats,
        c_squeeze=0.0,
    )
    assert np.allclose(ells[0], 1.0, rtol=1e-12)


def test_coupled_cane_model_ablated_matches_1d_harf() -> None:
    """CoupledCaneModel with 3D terms off reproduces Jacket + CapillaryModel."""
    inp, _ = _stack_sim_inputs(1)  # 2-ring nested stack
    proc = inp.with_process(Tmax_C=1860.0, Pcore=0.0, Pcap=(0.0, 0.0))
    mats = MaterialSet.build(proc)
    tens = solve_initial_tension(proc, mats, rtol=1e-9, xtol=1e-12)
    assert tens.run is not None and tens.run.ok
    cap_refs = [
        solve_capillary(
            CapillaryModel(
                proc, mats, i, 0.0, tens.run.traj, tens.run.z_stop
            ),
            rtol=1e-9,
        )
        for i in range(2)
    ]

    model = CoupledCaneModel(
        proc,
        mats,
        enable_load_share=False,
        enable_shielding=False,
        enable_nonslender_curv=False,
    )
    c_run = solve_cane_coupled(model, tens.tau0, rtol=1e-9)
    assert c_run.ok
    assert np.allclose(c_run.y_end[:4], tens.run.y_end, rtol=1e-6)
    for i in range(2):
        assert np.isclose(c_run.y_end[4 + 2 * i], cap_refs[i].uc_end, rtol=1e-6)
        assert np.isclose(c_run.y_end[5 + 2 * i], tens.run.y_end[3], rtol=1e-6)


@pytest.mark.parametrize("preset_idx", [0, 1, 2])
def test_cane_draw_1d_and_3d_conservation_across_nested_rings(
    preset_idx: int,
) -> None:
    """1-, 2-, and 3-ring draws conserve glass area and match stack_to_cane."""
    inp, stack = _stack_sim_inputs(preset_idx)
    res_1d = run_cane_draw(
        inp,
        CaneDrawInputs(S_stack_target=5.0, enable_3d_compensation=False),
        dz=1e-4,
    )
    assert res_1d.ok and res_1d.result is not None
    assert abs(res_1d.S_stack - 5.0) / 5.0 <= 1e-4
    assert 0.0 < res_1d.S_ie_st < 1.0
    assert len(res_1d.S_ce_st) == inp.nb_nested

    # Exact parity with src.scaling.stack_to_cane on 1D circular mode.
    drawn_stack = replace(
        stack,
        S_stack=res_1d.S_stack,
        S_ie_st=res_1d.S_ie_st,
        S_ce_st=res_1d.S_ce_st,
    )
    cane_alg = stack_to_cane(drawn_stack)
    assert res_1d.OD_c == pytest.approx(cane_alg.OD_c, rel=1e-6)
    assert res_1d.D_core_c == pytest.approx(cane_alg.D_core_c, rel=1e-6)
    for i in range(inp.nb_nested):
        assert res_1d.d_c[i] == pytest.approx(cane_alg.d_c[i], rel=1e-6)
        assert res_1d.t_c[i] == pytest.approx(cane_alg.t_c[i], rel=1e-6)

    # Two-Zone Non-Slender (3D-compensated) mode across 1/2/3 nested rings.
    res_3d = run_cane_draw(
        inp,
        CaneDrawInputs(S_stack_target=5.0, enable_3d_compensation=True),
        dz=1e-4,
    )
    assert res_3d.ok and res_3d.result is not None and res_3d.result.finite()
    assert abs(res_3d.S_stack - 5.0) / 5.0 <= 1e-4
    # Load sharing + shielding require higher furnace Tmax* than 1D jacket-only.
    assert res_3d.Tmax_C > res_1d.Tmax_C
    # Exact silica area conservation on jacket and every nested ring.
    assert (res_3d.OD_c**2 - res_3d.ID_c**2) * res_3d.S_stack**2 == pytest.approx(
        stack.OD_stack**2 - stack.ID_stack**2, rel=1e-5
    )
    sim = res_3d.result
    s_st_z, s_ie_z, s_ce_z = compute_cane_scaling_profiles(sim)
    assert s_st_z[-1] == pytest.approx(res_3d.S_stack, rel=1e-12)
    assert s_ie_z[-1] == pytest.approx(res_3d.S_ie_st, rel=1e-12)
    for i, ring in enumerate(inp.rings):
        assert s_ce_z[i][-1] == pytest.approx(res_3d.S_ce_st[i], rel=1e-12)
        Rc_end = float(sim.Rc[i][-1])
        rc_end = float(sim.rc[i][-1])
        assert (Rc_end**2 - rc_end**2) * res_3d.S_stack**2 == pytest.approx(
            ring.Rc0**2 - ring.rc0**2, rel=1e-5
        )
        # Velocity split satisfies exact end BCs and strict positivity.
        assert np.isclose(sim.w_cap_z[i][0], inp.w0, rtol=1e-6)
        assert np.isclose(sim.w_cap_z[i][-1], sim.w[-1], rtol=1e-6)
        assert np.all(sim.w_cap_z[i] > 0.5 * sim.w)
        # Elliptical wall area conservation.
        a_i, b_i, t_i, _, _ = elliptical_wall_and_axes(
            Rc_end, rc_end, res_3d.ellipticity[i]
        )
        assert np.isclose(t_i, res_3d.t_c_ell[i], rtol=1e-9)
        p_mid = ellipse_perimeter_ramanujan(a_i + 0.5 * t_i, b_i + 0.5 * t_i)
        assert np.isclose(
            p_mid * t_i, math.pi * (Rc_end**2 - rc_end**2), rtol=1e-6
        )

    # Physical ordering for nested rings: T_c,k <= T_c,k-1 < T_J and e_2 < e_1.
    assert res_3d.dT_cap_neck_K[0] < 0.0
    assert res_3d.ellipticity[0] > 1.0
    if inp.nb_nested >= 2:
        assert res_3d.dT_cap_neck_K[1] <= res_3d.dT_cap_neck_K[0]
        assert 1.0 <= res_3d.ellipticity[1] < res_3d.ellipticity[0]
        assert len(res_3d.max_nested_radial_ratio) == inp.nb_nested - 1
    if inp.nb_nested >= 3:
        assert res_3d.dT_cap_neck_K[2] <= res_3d.dT_cap_neck_K[1]
        assert 1.0 <= res_3d.ellipticity[2] <= res_3d.ellipticity[1]


def test_cane_draw_lab_lorentzian_2p8N_benchmark() -> None:
    """24x22 mm 8-cap stack at 286 g (~2.8 N) exhibits expected 3D signatures."""
    cfg_path = _REPO_ROOT / "reference" / "harf_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())["simulation"]
        furnace_expr = cfg["furnace_profile_expr"]
        L_val, Lfour_val = float(cfg["L"]), float(cfg["Lfour"])
    else:
        furnace_expr = "0.93/(1+((z-0.126)/0.06)^2)"
        L_val, Lfour_val = 0.3, 0.2

    sim_lab = SimulationInputs(
        r0=mm_to_m(22.0) / 2.0,
        R0=mm_to_m(24.0) / 2.0,
        rings=(RingSpec(Rc0=mm_to_m(4.5) / 2.0, rc0=mm_to_m(4.275) / 2.0),),
        n_capillaries=8,
        w0=mm_per_min_to_m_per_s(20.0),
        tension=grams_to_newtons(286.0),
        L=L_val,
        Lfour=Lfour_val,
        Tmax_C=2040.0,
        Pcore=0.0,
        Pcap=(0.0,),
        furnace_profile_expr=furnace_expr,
    )
    res = run_cane_draw(
        sim_lab,
        CaneDrawInputs(
            S_stack_target=8.29,
            Tmax_min_C=1850.0,
            Tmax_max_C=2250.0,
            enable_3d_compensation=True,
        ),
        dz=1e-4,
    )
    assert res.ok and res.result is not None and res.result.finite()
    assert res.slenderness_eps > 0.35
    assert res.max_neck_slope > 0.30
    assert res.dT_cap_neck_K[0] < -5.0
    assert res.max_dw_cap_rel[0] > 0.05
    assert res.ellipticity[0] > 1.05
    assert res.t_c_ell[0] < res.t_c[0]
    assert res.effective_t_c[0] == res.t_c_ell[0]
    assert res.effective_D_core_c == res.D_core_c_ell


def test_cane_draw_hard_locks_ambient_pressures() -> None:
    """Even if caller supplies non-zero pressures, solver locks P = 0 Pa."""
    inp, _ = _stack_sim_inputs(0)
    non_ambient = inp.with_process(Pcore=2500.0, Pcap=(8000.0,))
    res = run_cane_draw(
        non_ambient, CaneDrawInputs(S_stack_target=5.0, enable_3d_compensation=True)
    )
    assert res.ok and res.result is not None
    assert res.result.inputs.Pcore == 0.0
    assert res.result.inputs.Pcap == (0.0,)


def test_cane_draw_structure_and_tension_sensitivity() -> None:
    """Lower tension or thicker stack tube increases surface-tension collapse."""
    inp_low, _ = _stack_sim_inputs(0, tension_g=40.0)
    inp_high, _ = _stack_sim_inputs(0, tension_g=200.0)
    cfg = CaneDrawInputs(S_stack_target=5.0, enable_3d_compensation=False)
    res_low = run_cane_draw(inp_low, cfg)
    res_high = run_cane_draw(inp_high, cfg)
    assert res_low.ok and res_high.ok
    assert res_high.Tmax_C < res_low.Tmax_C
    assert res_high.S_ce_st[0] > res_low.S_ce_st[0]

    inp_thin, _ = _stack_sim_inputs(0, tension_g=84.0)
    inp_thick = replace(inp_thin, R0=inp_thin.R0 * 1.25)
    res_thin = run_cane_draw(inp_thin, cfg)
    res_thick = run_cane_draw(inp_thick, cfg)
    assert res_thin.ok and res_thick.ok
    assert res_thick.S_ce_st[0] < res_thin.S_ce_st[0]


def test_cane_sweep_s_stack_and_tension() -> None:
    """1D sweeps over S_stack and tension produce smooth physical trends."""
    inp, _ = _stack_sim_inputs(0)
    cfg = CaneDrawInputs(S_stack_target=5.0, enable_3d_compensation=False)
    sw_s = run_cane_sweep(
        inp,
        cfg,
        CaneSweepInputs(parameter="S_stack", start=3.0, stop=6.0, n_points=3),
    )
    assert sw_s.ok
    assert np.all(np.isfinite(sw_s.Tmax_C))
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
        inp,
        CaneDrawInputs(
            S_stack_target=5.0,
            Tmax_min_C=1200.0,
            Tmax_max_C=1500.0,
            enable_3d_compensation=False,
        ),
    )
    assert too_cold.status == SimulationStatus.INFEASIBLE
    assert "Tmax max" in too_cold.advice

    too_hot = run_cane_draw(
        inp,
        CaneDrawInputs(
            S_stack_target=5.0,
            Tmax_min_C=2000.0,
            Tmax_max_C=2200.0,
            enable_3d_compensation=False,
        ),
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
        CaneDrawInputs(enable_3d_compensation="yes").validate()  # type: ignore[arg-type]
    with pytest.raises(InputError):
        CaneDrawInputs(f_enclosure=1.2).validate()
    with pytest.raises(InputError):
        CaneDrawInputs(c_squeeze=-0.1).validate()
    with pytest.raises(InputError):
        CaneSweepInputs(parameter="bad", start=1.0, stop=2.0, n_points=3).validate()

    bad_res = run_cane_draw(inp, CaneDrawInputs(S_stack_target=0.5))
    assert bad_res.status == SimulationStatus.INPUT_ERROR
