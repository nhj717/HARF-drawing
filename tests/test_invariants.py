"""Package-level invariants and MATLAB v1.5 default parity.

Covers: repository toolchain sanity, exact v1.5 defaults (radii vs
diameters!), geometry invariants, derived-target consistency, and the
validated default jacket trajectory (cross-checked against an
independent DOP853 prototype of ``RK_perso.m``).
"""

import itertools
import math
from dataclasses import replace

import numpy as np
import pytest

import src
from src.materials import MaterialSet
from src.models import (
    DEFAULT_D0_MM,
    DEFAULT_DC0_MM,
    CaneDrawInputs,
    InputError,
    RingSpec,
    SimulationInputs,
    SimulationStatus,
    TargetError,
    compute_derived_targets,
    default_optimization_inputs,
    default_ring_specs,
    default_simulation_inputs,
    grams_to_newtons,
    mm_per_min_to_m_per_s,
    r_contact_radius,
)
from src.physics import (
    CoupledCaneModel,
    JacketModel,
    ellipse_perimeter_ramanujan,
    elliptical_wall_and_axes,
    silica_wall_ir_transmittance,
    solve_cane_coupled,
    solve_jacket,
)
from src.scaling import cane_to_stack, get_scaling_presets
from src.solvers import run_cane_draw

# --------------------------------------------------------------------------
# Toolchain / package
# --------------------------------------------------------------------------


def test_package_imports() -> None:
    """The src package imports and exposes its public modules."""
    assert src.__doc__ is not None
    for mod in ("models", "expressions", "materials", "physics",
                "solvers", "io_utils", "scaling", "sem_metrology"):
        assert hasattr(src, mod)


def test_scientific_stack_available() -> None:
    """numpy and scipy are importable with expected major versions."""
    import scipy

    assert np.array([1.0, 2.0]).sum() == 3.0
    assert int(scipy.__version__.split(".")[0]) >= 1


# --------------------------------------------------------------------------
# MATLAB v1.5 defaults (verified against HARF_drawing.mlapp
# createComponents: D0=8.3556 mm, d0=2.4 mm, Dc0=0.48 mm, ...)
# --------------------------------------------------------------------------


def test_default_jacket_geometry_uses_radii():
    """Jacket D0/d0 are diameters; inputs must hold radii (half)."""
    inp = default_simulation_inputs(nb_nested=1)
    assert inp.R0 == pytest.approx(mm_to_m(DEFAULT_D0_MM) / 2.0)
    assert inp.r0 == pytest.approx(mm_to_m(2.4) / 2.0)
    assert inp.R0 == pytest.approx(8.3556e-3 / 2, rel=1e-12)
    assert inp.r0 == pytest.approx(1.2e-3, rel=1e-12)


def test_default_process_conditions():
    inp = default_simulation_inputs(nb_nested=1)
    assert inp.w0 == pytest.approx(4e-3 / 60.0, rel=1e-15)
    assert inp.tension == pytest.approx(84e-3 * 9.81, rel=1e-15)
    assert inp.Pcore == pytest.approx(15.6 * 100.0, rel=1e-15)
    assert inp.Pcap == (63.4 * 100.0,)
    assert inp.L == 0.1 and inp.Lfour == 0.065
    assert inp.Tmax_C == 1806.9
    assert inp.Text_C == 20.0 and inp.dT0 == 500.0
    assert inp.sigma == 5.67e-8 and inp.N_heat == 100.0
    assert inp.g == 9.81 and inp.n_capillaries == 2


def test_default_ring_geometry_uses_radii():
    rings = default_ring_specs(3)
    assert len(rings) == 3
    for i, ring in enumerate(rings):
        scale = 0.5**i  # nested rings shrink geometrically
        assert ring.Rc0 == pytest.approx(
            mm_to_m(DEFAULT_DC0_MM) / 2.0 * scale
        )
        assert ring.rc0 == pytest.approx(mm_to_m(0.3936) / 2.0 * scale)
        # the wall ratio dc0/Dc0 = 0.82 is preserved on every ring
        assert ring.rc0 / ring.Rc0 == pytest.approx(0.82, rel=1e-12)
    # the default preform is strictly nested
    for outer, inner in itertools.pairwise(rings):
        assert inner.Rc0 < outer.rc0


def mm_to_m(v: float) -> float:
    return float(v) * 1e-3


def test_nested_identical_defaults_rejected_like_matlab():
    """MATLAB alerts 'Dc02>=dc01' when nested placeholder rings overlap."""
    good = default_simulation_inputs(nb_nested=2)
    good.validate()  # the scaled defaults are strictly nested
    bad = replace(good, rings=(good.rings[0], good.rings[0]))
    with pytest.raises(InputError):
        bad.validate()
    opt = default_optimization_inputs(nb_nested=2)
    with pytest.raises(TargetError):
        compute_derived_targets(bad, opt)


# --------------------------------------------------------------------------
# Geometry invariants
# --------------------------------------------------------------------------


def test_delta_j0_invariant():
    inp = default_simulation_inputs(nb_nested=1)
    assert inp.delta_J0 == pytest.approx(
        (inp.R0**2 - inp.r0**2) * inp.w0, rel=1e-15
    )
    assert inp.delta_J0 > 0.0


def test_delta_c0_invariant():
    inp = default_simulation_inputs(nb_nested=1)
    ring = inp.rings[0]
    assert inp.delta_c0(0) == pytest.approx(
        (ring.Rc0**2 - ring.rc0**2) * inp.w0, rel=1e-15
    )


def test_capillary_deltas_chain():
    inp = default_simulation_inputs(nb_nested=3)
    deltas = inp.capillary_deltas()
    assert deltas == (
        inp.Pcap[0] - inp.Pcore,
        inp.Pcap[1] - inp.Pcap[0],
        inp.Pcap[2] - inp.Pcap[1],
    )


def test_r_contact_radius_formula():
    rc = r_contact_radius(1.2e-3, 2)
    s = math.sin(math.pi / 2.0)
    assert rc == pytest.approx(1.2e-3 * s / (1.0 + s), rel=1e-15)
    arr = r_contact_radius(np.array([1e-3, 2e-3]), 3)
    assert isinstance(arr, np.ndarray)


def test_with_process_returns_valid_copy():
    inp = default_simulation_inputs(nb_nested=1)
    out = inp.with_process(Tmax_C=1900.0, Pcore=2000.0, Pcap=(7000.0,))
    assert out is not inp
    assert out.Tmax_C == 1900.0 and out.Pcore == 2000.0
    assert out.Pcap == (7000.0,)
    assert out.R0 == inp.R0
    out.validate()


# --------------------------------------------------------------------------
# Derived targets (RunButton_2Pushed rules)
# --------------------------------------------------------------------------


def test_derived_targets_default_values():
    """Default targets match the independently validated prototype."""
    inp = default_simulation_inputs(nb_nested=1)
    opt = default_optimization_inputs(nb_nested=1)
    tgt = compute_derived_targets(inp, opt)
    assert tgt.tf == pytest.approx(3.5e-6)
    assert tgt.Rcf == pytest.approx(55e-6, rel=1e-12)
    assert tgt.rcf == pytest.approx(51.5e-6, rel=1e-12)
    assert tgt.wf == pytest.approx(3.374873e-3, rel=1e-6)
    assert tgt.rf == pytest.approx(156e-6 / 2 + 2 * 55e-6, rel=1e-12)
    assert tgt.Rf == pytest.approx(
        math.sqrt(tgt.rf**2 + inp.delta_J0 / tgt.wf), rel=1e-12
    )
    assert tgt.Rf == pytest.approx(5.930279e-4, rel=1e-6)
    assert tgt.wf > inp.w0  # draw ratio > 1


def test_derived_targets_ring2_area_conservation():
    """Nested ring targets conserve the ring area flux at w = wf."""
    inp = default_simulation_inputs(nb_nested=2)
    rings = list(inp.rings)
    rings[1] = RingSpec(Rc0=0.12e-3, rc0=0.10e-3)
    inp = SimulationInputs(
        r0=inp.r0, R0=inp.R0, rings=tuple(rings), Pcap=inp.Pcap
    )
    opt = default_optimization_inputs(nb_nested=2)
    tgt = compute_derived_targets(inp, opt)
    (Rcf2, rcf2) = tgt.ring_targets[1]
    assert 0.0 < rcf2 < Rcf2 < tgt.rcf  # strictly nested
    # area flux conservation: Rcf2^2 - rcf2^2 = (Rc02^2 - rc02^2) w0/wf
    area = Rcf2**2 - rcf2**2
    expected = (rings[1].Rc0**2 - rings[1].rc0**2) * inp.w0 / tgt.wf
    assert area == pytest.approx(expected, rel=1e-12)


# --------------------------------------------------------------------------
# Validated default trajectory (independent prototype of RK_perso.m)
# --------------------------------------------------------------------------


def test_default_jacket_matches_validated_prototype():
    """Default draw reproduces the validated DOP853 prototype run.

    Reference values computed by an independent transcription of
    ``RK_perso.m`` (rtol=1e-9, atol=1e-13, chained hot/cold segments):
    tau0* = 0.858952459, tau(L) = 0.824040, w(L) = 1.225627e-3 m/s,
    R(L) = 9.832618e-4 m, r(L) = 3.094167e-4 m.
    """
    inp = default_simulation_inputs(nb_nested=1)
    mats = MaterialSet.build(inp)
    model = JacketModel(inp, mats)
    tau0 = 0.858952459
    run = solve_jacket(model, tau0)
    assert run.ok
    assert run.status == SimulationStatus.SUCCESS
    assert run.z_stop == pytest.approx(inp.L)
    wL, uJL = float(run.y_end[1]), float(run.y_end[2])
    assert float(run.y_end[0]) == pytest.approx(0.824040, abs=1e-7)
    assert wL == pytest.approx(1.225627e-3, rel=1e-6)
    assert math.sqrt(uJL / wL) == pytest.approx(9.832618e-4, rel=1e-6)
    assert math.sqrt((uJL - inp.delta_J0) / wL) == pytest.approx(
        3.094167e-4, rel=1e-5
    )


def test_simulation_status_enum_complete():
    names = {s.name for s in SimulationStatus}
    assert {
        "SUCCESS",
        "INPUT_ERROR",
        "INFEASIBLE",
        "TENSION_LOSS",
        "JACKET_COLLAPSE",
        "JACKET_BLOWUP",
        "VELOCITY_BLOWUP",
        "VELOCITY_COLLAPSE",
        "CAPILLARY_COLLAPSE",
        "CAPILLARY_BLOWUP",
        "DIVERGED",
        "CANCELLED",
    } <= names


def test_scaling_presets_forward_invariants() -> None:
    """The scaling presets satisfy the stage-chain invariants."""
    from src.scaling import (
        CO_FED_VACUUM,
        compute_forward_scaling,
        get_scaling_presets,
    )

    presets = get_scaling_presets()
    assert len(presets) == 4
    for preset in presets[:3]:
        res = compute_forward_scaling(
            preset.cane, preset.jacket, preset.factors
        )
        assert res.feasibility.all_ok
        # zeta_F = zeta_E / S_c and zeta_G = S_ie * zeta_F.
        assert res.stages["F"].zeta == pytest.approx(
            res.stages["E"].zeta / res.S_c, rel=1e-12
        )
        assert res.stages["G"].zeta == pytest.approx(
            preset.factors.S_ie * res.stages["F"].zeta, rel=1e-12
        )
        # Jacket silica area conservation (fed vacuum coupling).
        if preset.factors.coupling is CO_FED_VACUUM:
            rhs = (
                preset.jacket.OD_j**2 - preset.jacket.ID_j**2
                + preset.cane.OD_c**2 - res.stages["E"].zeta**2
            )
            for name in ("F", "G", "H"):
                stage = res.stages[name]
                assert preset.factors.S_j**2 * (
                    stage.OD_j**2 - stage.zeta**2
                ) == pytest.approx(rhs, rel=1e-12)
    # The legacy Excel preset has a negative cane wall: NaN-tolerant.
    legacy = presets[3]
    res = compute_forward_scaling(legacy.cane, legacy.jacket, legacy.factors)
    assert res.feasibility.cane_wall_positive is False
    assert not res.feasibility.all_ok


def test_cane_draw_zero_surface_tension_analytical_limit() -> None:
    """Closed-form analytical limit: gamma -> 0+, P=0 -> S_ie_st = S_ce_st = 1."""
    preset = get_scaling_presets()[1]
    stack = cane_to_stack(
        preset.cane,
        S_ie_st=1.0,
        S_ce_st=(1.0,) * len(preset.cane.d_c),
        S_stack=5.0,
    )
    rings = tuple(
        RingSpec(Rc0=D / 2.0, rc0=d / 2.0, gamma_expr="1e-12")
        for D, d in zip(stack.Delta_st, stack.d_st, strict=True)
    )
    inp = SimulationInputs(
        r0=stack.ID_stack / 2.0,
        R0=stack.OD_stack / 2.0,
        rings=rings,
        n_capillaries=stack.n_cap,
        w0=mm_per_min_to_m_per_s(4.0),
        tension=grams_to_newtons(84.0),
        Pcore=0.0,
        Pcap=(0.0,) * len(rings),
        gamma_expr="1e-12",
    )
    res = run_cane_draw(
        inp, CaneDrawInputs(S_stack_target=5.0, enable_3d_compensation=False)
    )
    assert res.ok
    assert np.isclose(res.S_stack, 5.0, rtol=1e-6)
    assert np.isclose(res.S_ie_st, 1.0, rtol=1e-6)
    assert all(np.isclose(s, 1.0, rtol=1e-6) for s in res.S_ce_st)
    assert np.isclose(res.OD_c, stack.OD_stack / 5.0, rtol=1e-6)
    assert np.isclose(res.ID_c, stack.ID_stack / 5.0, rtol=1e-6)


def test_two_zone_cane_analytical_limits_and_conservation() -> None:
    """Closed-form analytical anchors and conservation for 3D-compensated cane."""
    # Analytical limits for IR transmittance and Ramanujan ellipse geometry.
    assert np.isclose(
        silica_wall_ir_transmittance(0.0, R_fresnel=0.0), 1.0, rtol=1e-12
    )
    assert 0.45 < silica_wall_ir_transmittance(1e-3) < 0.60
    assert np.isclose(
        ellipse_perimeter_ramanujan(2.5e-3, 2.5e-3),
        2.0 * math.pi * 2.5e-3,
        rtol=1e-12,
    )
    a_in, b_in, t_ell, a_out, b_out = elliptical_wall_and_axes(
        2.25e-3, 2.1375e-3, 1.0
    )
    assert np.isclose(t_ell, 2.25e-3 - 2.1375e-3, rtol=1e-12)
    assert np.isclose(a_in, b_in, rtol=1e-12)
    assert np.isclose(a_out, b_out, rtol=1e-12)

    # CoupledCaneModel ablated to 1D slender/isothermal matches JacketModel.
    preset = get_scaling_presets()[1]
    stack = cane_to_stack(
        preset.cane, S_ie_st=1.0, S_ce_st=(1.0, 1.0), S_stack=5.0
    )
    inp = SimulationInputs(
        r0=stack.ID_stack / 2.0,
        R0=stack.OD_stack / 2.0,
        rings=tuple(
            RingSpec(Rc0=D / 2.0, rc0=d / 2.0)
            for D, d in zip(stack.Delta_st, stack.d_st, strict=True)
        ),
        n_capillaries=stack.n_cap,
        w0=mm_per_min_to_m_per_s(4.0),
        tension=grams_to_newtons(84.0),
        Tmax_C=1860.0,
        Pcore=0.0,
        Pcap=(0.0, 0.0),
    )
    mats = MaterialSet.build(inp)
    j_run = solve_jacket(JacketModel(inp, mats), 0.90, rtol=1e-9)
    c_mod = CoupledCaneModel(
        inp,
        mats,
        enable_load_share=False,
        enable_shielding=False,
        enable_nonslender_curv=False,
    )
    c_run = solve_cane_coupled(c_mod, 0.90, rtol=1e-9)
    assert j_run.ok and c_run.ok
    assert np.allclose(c_run.y_end[:4], j_run.y_end, rtol=1e-6)

    # Full 2-ring Two-Zone Non-Slender solve: conservation + nested ordering.
    res = run_cane_draw(
        inp,
        CaneDrawInputs(S_stack_target=5.0, enable_3d_compensation=True),
        dz=1e-4,
    )
    assert res.ok and res.result is not None and res.result.finite()
    assert np.isclose(res.S_stack, 5.0, rtol=1e-4)
    # Exact silica area conservation on jacket and both nested rings.
    assert np.isclose(
        (res.OD_c**2 - res.ID_c**2) * res.S_stack**2,
        stack.OD_stack**2 - stack.ID_stack**2,
        rtol=1e-5,
    )
    for i, ring in enumerate(inp.rings):
        Rc_end = float(res.result.Rc[i][-1])
        rc_end = float(res.result.rc[i][-1])
        assert np.isclose(
            (Rc_end**2 - rc_end**2) * res.S_stack**2,
            ring.Rc0**2 - ring.rc0**2,
            rtol=1e-5,
        )
        # Boundary velocities match w0 and Vf identically.
        assert np.isclose(res.result.w_cap_z[i][0], inp.w0, rtol=1e-6)
        assert np.isclose(
            res.result.w_cap_z[i][-1], res.result.w[-1], rtol=1e-6
        )
    # Nested radiative cooling & ovoid ordering: T_c2 <= T_c1 < T_J, 1 <= e2 < e1.
    assert res.dT_cap_neck_K[1] <= res.dT_cap_neck_K[0] < 0.0
    assert 1.0 <= res.ellipticity[1] < res.ellipticity[0]
