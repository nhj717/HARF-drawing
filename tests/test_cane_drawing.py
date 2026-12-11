"""Physics, solver, and algebraic parity tests for ambient cane drawing."""

from __future__ import annotations

import threading
from dataclasses import replace

import numpy as np
import pytest

from src.models import (
    CaneDrawInputs,
    CaneSweepInputs,
    InputError,
    RingSpec,
    SimulationInputs,
    SimulationStatus,
    grams_to_newtons,
    mm_per_min_to_m_per_s,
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
        CaneSweepInputs(parameter="bad", start=1.0, stop=2.0, n_points=3).validate()

    bad_res = run_cane_draw(inp, CaneDrawInputs(S_stack_target=0.5))
    assert bad_res.status == SimulationStatus.INPUT_ERROR
