"""High-level solvers: initial tension, direct simulation, optimization.

Public entry points (all crash-proof: they never raise unhandled
exceptions on bad physics and always return structured results):

* :func:`solve_initial_tension` -- Brent root-find of the initial
  tension ``tau0`` such that ``tau(L) = tau_target``.
* :func:`solve_capillary_delta_p` -- Brent root-find of the pressure
  difference ``DeltaP_i`` such that ``Rc_i(L) = Rcf_i``.
* :func:`run_direct_simulation` -- full jacket + capillary run.
* :func:`run_optimization` -- coarse (Tmax, Pcore) grid scan, bounded
  TRF refinement, per-ring ``DeltaP_i`` recovery and final
  high-precision direct simulation.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, least_squares

from src.expressions import ExpressionError
from src.materials import MaterialSet
from src.models import (
    CaneDrawInputs,
    CaneDrawResult,
    CaneSweepInputs,
    CaneSweepResult,
    ChannelTopBC,
    DerivedTargets,
    FailureDiagnostics,
    InputError,
    OptimizationInputs,
    OptimizationResult,
    ProgressCallback,
    SimulationInputs,
    SimulationResult,
    SimulationStatus,
    TargetError,
    compute_derived_targets,
)
from src.physics import (
    CAPILLARY_ATOL,
    DEFAULT_DZ,
    DEFAULT_RTOL,
    JACKET_ATOL,
    CapillaryModel,
    CapillaryRun,
    ComputationCancelled,
    JacketModel,
    JacketRun,
    assemble_simulation_result,
    solve_capillaries_top_blocked,
    solve_capillary,
    solve_core_top_blocked,
    solve_jacket,
    uniform_grid,
)

__all__ = [
    "DeltaPSolution",
    "TensionSolution",
    "compute_cane_scaling_profiles",
    "run_cane_draw",
    "run_cane_sweep",
    "run_direct_simulation",
    "run_optimization",
    "solve_capillary_delta_p",
    "solve_initial_tension",
]

#: A draw whose final speed is within this relative margin of ``w0``
#: never thinned the preform (frozen, ultra-viscous material).
_NO_DRAW_REL_TOL = 1e-6

#: A tension solve whose best run lands within this relative residual
#: of the target is accepted: on tiny targets (e.g. 1e-9 N) the strict
#: 1e-8 relative tolerance is below the achievable root-find precision.
_TENSION_NEAR_TOL = 1e-3

#: Failure families of the tension root-find: a bore/wall collapse or a
#: tension loss behaves like ``tau(L) << tau_target`` (negative residual
#: pushes the bracket upward), every blow-up/divergence behaves like
#: ``tau(L) >> tau_target`` (positive residual pushes it downward).
_TENSION_NEGATIVE = frozenset(
    {SimulationStatus.TENSION_LOSS, SimulationStatus.VELOCITY_COLLAPSE}
)

#: Failure families of the (Tmax, Pcore) optimization residual.  The
#: penalty vectors extrapolate the residuals along the direction the
#: failed run was heading (collapse => R/r -> inf; velocity blow-up =>
#: over-drawn fiber; jacket blow-up => R -> inf but R/r -> 1).
_TP_PENALTY = {
    SimulationStatus.TENSION_LOSS: (1.0, 1.0),
    SimulationStatus.JACKET_COLLAPSE: (1.0, 1.0),
    SimulationStatus.VELOCITY_COLLAPSE: (1.0, 1.0),
    SimulationStatus.JACKET_BLOWUP: (1.0, -1.0),
    SimulationStatus.VELOCITY_BLOWUP: (-1.0, -1.0),
    SimulationStatus.DIVERGED: (-1.0, -1.0),
}


def _notify(progress: ProgressCallback | None, message: str, frac: float):
    """Invoke a progress callback, swallowing any exception it raises."""
    if progress is None:
        return
    try:
        progress(message, frac)
    except Exception:  # noqa: BLE001, S110 - the UI must never break the solve
        pass


def _check_cancel(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ComputationCancelled()


# --------------------------------------------------------------------------
# Initial tension
# --------------------------------------------------------------------------


@dataclass
class TensionSolution:
    """Outcome of the initial-tension root-find."""

    tau0: float
    run: JacketRun | None
    residual: float
    converged: bool
    bracket: tuple[float, float]
    n_evals: int
    message: str = ""


def solve_initial_tension(
    inputs: SimulationInputs,
    materials: MaterialSet | None = None,
    *,
    rtol: float = DEFAULT_RTOL,
    atol=JACKET_ATOL,
    xtol: float = 1e-12,
    pcore_fn: Callable[[float], float] | None = None,
    cancel_event=None,
    progress: ProgressCallback | None = None,
) -> TensionSolution:
    """Find ``tau0`` so that ``tau(L) = inputs.tension``.

    Uses ``brentq`` on ``F(tau0) = tau(L) - tau_target`` with a
    geometrically expanding bracket ``[tau_t/2^k, 2 tau_t 2^k]``.
    Failed runs return signed penalties (``-tau_t xi`` on collapse /
    tension loss, ``+10 tau_t xi`` on blow-up / divergence) so the
    root-find stays monotone across breakdown regimes.
    """
    if materials is None:
        materials = MaterialSet.build(inputs)
    model = JacketModel(inputs, materials, pcore_fn=pcore_fn)
    target = inputs.tension
    L = inputs.L
    state = {"n": 0, "best": None}  # best (|F|, tau0, run)

    def eval_F(tau0: float):
        _check_cancel(cancel_event)
        run = solve_jacket(
            model, tau0, rtol=rtol, atol=atol, cancel_event=cancel_event
        )
        state["n"] += 1
        if run.ok:
            value = float(run.y_end[0]) - target
        else:
            xi = 1.0 + (L - run.z_stop) / L
            if run.status in _TENSION_NEGATIVE:
                value = -target * xi
            else:
                value = 10.0 * target * xi
        best = state["best"]
        if best is None or abs(value) < best[0]:
            state["best"] = (abs(value), float(tau0), run)
        return value, run

    _notify(progress, "Solving initial tension", 0.05)
    a, b = 0.5 * target, 2.0 * target
    Fa, _ = eval_F(a)
    Fb, _ = eval_F(b)
    bracket = (a, b)
    for _ in range(60):
        if Fa <= 0.0 <= Fb:
            break
        moved = False
        if Fa > 0.0 and a > 1e-15:
            a *= 0.5
            Fa, _ = eval_F(a)
            moved = True
        if Fb < 0.0 and b < 1e6 * max(target, 1.0):
            b *= 2.0
            Fb, _ = eval_F(b)
            moved = True
        bracket = (a, b)
        if not moved:
            break

    if not (Fa <= 0.0 <= Fb):
        _, tau_best, run_best = state["best"]
        return TensionSolution(
            tau0=tau_best,
            run=run_best,
            residual=math.inf,
            converged=False,
            bracket=bracket,
            n_evals=state["n"],
            message=(
                "No initial tension achieves the target draw tension "
                f"inside the bracket [{a:.3g}, {b:.3g}] N."
            ),
        )

    def f(tau0: float) -> float:
        value, _ = eval_F(tau0)
        return value

    tau0 = brentq(f, a, b, xtol=xtol, maxiter=200)
    _, run = eval_F(tau0)
    if run.ok:
        residual = abs(float(run.y_end[0]) - target) / target
    else:  # pragma: no cover - root landed on a penalty plateau
        residual = math.inf
    return TensionSolution(
        tau0=tau0,
        run=run,
        residual=residual,
        converged=bool(run.ok and residual <= 1e-8),
        bracket=bracket,
        n_evals=state["n"],
        message="",
    )


# --------------------------------------------------------------------------
# Capillary pressure difference
# --------------------------------------------------------------------------


@dataclass
class DeltaPSolution:
    """Outcome of the per-ring pressure-difference root-find."""

    delta_p: float
    converged: bool
    residual: float
    ring: int
    bracket: tuple[float, float]
    n_evals: int
    message: str = ""


def solve_capillary_delta_p(
    jacket_run: JacketRun,
    inputs: SimulationInputs,
    materials: MaterialSet,
    ring_index: int,
    Rcf: float,
    *,
    dP_range: tuple[float, float] | None = None,
    rtol: float = DEFAULT_RTOL,
    atol=CAPILLARY_ATOL,
    xtol: float = 1e-6,
    cancel_event=None,
    progress: ProgressCallback | None = None,
    strict_bounds: bool = False,
) -> DeltaPSolution:
    """Find ``DeltaP_i`` so that ``Rc_i(L) = Rcf_i`` (decoupled 1-DOF).

    ``F(DeltaP_i) = (Rc_i(L) - Rcf_i)/Rcf_i`` is strictly increasing;
    collapsed runs return ``(sqrt(Delta_c0/w(L)) - Rcf_i)/Rcf_i - xi``
    and blown-up runs ``(10 Rc0_i - Rcf_i)/Rcf_i + 10 xi`` so the Brent
    root-find stays monotone across breakdown regimes.

    With ``strict_bounds=True`` the supplied ``dP_range`` is enforced as
    a hard bound: the bracket is never expanded beyond it, so a target
    root lying outside the range returns a non-converged solution
    instead of silently ignoring the user's window.
    """
    traj = jacket_run.traj
    dc0 = inputs.delta_c0(ring_index)
    Rc0 = inputs.rings[ring_index].Rc0
    wL = float(jacket_run.y_end[1])
    z_end = jacket_run.z_stop
    state = {"n": 0}

    def eval_F(delta_p: float):
        _check_cancel(cancel_event)
        cap_model = CapillaryModel(
            inputs, materials, ring_index, delta_p, traj, z_end
        )
        run = solve_capillary(
            cap_model, rtol=rtol, atol=atol, cancel_event=cancel_event
        )
        state["n"] += 1
        if run.ok:
            RcL = math.sqrt(max(run.uc_end / wL, 0.0))
            return (RcL - Rcf) / Rcf, run
        xi = (1.0 + (z_end - run.z_stop) / z_end) if z_end > 0 else 2.0
        if run.status == SimulationStatus.CAPILLARY_COLLAPSE:
            return (math.sqrt(dc0 / wL) - Rcf) / Rcf - xi, run
        return (10.0 * Rc0 - Rcf) / Rcf + 10.0 * xi, run

    if dP_range is None:
        lo, hi = -1e4, 1e5
    else:
        lo, hi = float(dP_range[0]), float(dP_range[1])
    if not hi > lo:
        lo, hi = lo - 1.0, lo + 1.0
    span = max(hi - lo, 1.0)
    Flo, _ = eval_F(lo)
    Fhi, _ = eval_F(hi)
    for _ in range(60):
        if Flo <= 0.0 <= Fhi:
            break
        if strict_bounds:
            break  # the user's window is a hard bound
        if Flo > 0.0:
            lo -= span
            span *= 2.0
            Flo, _ = eval_F(lo)
        elif Fhi < 0.0:
            hi += span
            span *= 2.0
            Fhi, _ = eval_F(hi)
    bracket = (lo, hi)

    if not (Flo <= 0.0 <= Fhi):
        return DeltaPSolution(
            delta_p=float(lo if abs(Flo) <= abs(Fhi) else hi),
            converged=False,
            residual=math.inf,
            ring=ring_index + 1,
            bracket=bracket,
            n_evals=state["n"],
            message=(
                f"Ring {ring_index + 1}: no pressure difference inside "
                f"[{lo:.4g}, {hi:.4g}] Pa reaches Rcf = {Rcf:.3e} m."
            ),
        )

    def f(delta_p: float) -> float:
        value, _ = eval_F(delta_p)
        return value

    delta_p = brentq(f, lo, hi, xtol=xtol, maxiter=200)
    Ffinal, run = eval_F(delta_p)
    return DeltaPSolution(
        delta_p=float(delta_p),
        converged=bool(run.ok and abs(Ffinal) <= 1e-8),
        residual=abs(Ffinal),
        ring=ring_index + 1,
        bracket=bracket,
        n_evals=state["n"],
    )


# --------------------------------------------------------------------------
# Direct simulation
# --------------------------------------------------------------------------


def _empty_result(
    inputs: SimulationInputs,
    status: SimulationStatus,
    message: str,
    advice: str,
    elapsed_s: float,
) -> SimulationResult:
    one = np.zeros(1)
    return SimulationResult(
        status=status,
        inputs=inputs,
        z=one.copy(),
        tau=one.copy(),
        w=one.copy(),
        T=one.copy(),
        Ta=one.copy(),
        R=one.copy(),
        r=one.copy(),
        Rc=(),
        rc=(),
        diagnostics=FailureDiagnostics(
            status=status,
            z_stop=0.0,
            message=message,
            advice=advice,
        ),
        elapsed_s=elapsed_s,
    )


def _solve_capillaries(
    inputs: SimulationInputs,
    materials: MaterialSet,
    jacket_run: JacketRun,
    *,
    rtol: float = DEFAULT_RTOL,
    atol=CAPILLARY_ATOL,
    cancel_event=None,
) -> tuple[CapillaryRun, ...]:
    if jacket_run.z_stop <= 0.0:
        return ()
    deltas = inputs.capillary_deltas()
    runs = []
    for i in range(inputs.nb_nested):
        cap_model = CapillaryModel(
            inputs,
            materials,
            i,
            deltas[i],
            jacket_run.traj,
            jacket_run.z_stop,
        )
        runs.append(
            solve_capillary(
                cap_model, rtol=rtol, atol=atol, cancel_event=cancel_event
            )
        )
    return tuple(runs)


def run_direct_simulation(
    inputs: SimulationInputs,
    *,
    dz: float = DEFAULT_DZ,
    rtol: float = DEFAULT_RTOL,
    atol=JACKET_ATOL,
    xtol_tau: float = 1e-12,
    cancel_event=None,
    progress: ProgressCallback | None = None,
) -> SimulationResult:
    """Run one complete drawing simulation (never raises).

    Invalid inputs or material expressions return an ``INPUT_ERROR``
    result; breakdowns (collapse, blow-up, tension loss...) return
    partial trajectories on ``[0, z_stop]`` with actionable
    diagnostics.
    """
    start = time.perf_counter()
    try:
        inputs.validate()
    except InputError as exc:
        return _empty_result(
            inputs,
            SimulationStatus.INPUT_ERROR,
            f"Invalid simulation inputs: {exc}",
            "Fix the highlighted input fields and retry.",
            time.perf_counter() - start,
        )
    except TypeError as exc:
        return _empty_result(
            inputs,
            SimulationStatus.INPUT_ERROR,
            f"Malformed simulation inputs: {exc}",
            "Every numeric field must be a scalar number.",
            time.perf_counter() - start,
        )
    try:
        materials = MaterialSet.build(inputs)
        materials.validate(inputs)
    except ExpressionError as exc:
        return _empty_result(
            inputs,
            SimulationStatus.INPUT_ERROR,
            f"Invalid material expression: {exc}",
            "Check the viscosity / surface tension / profile formulas.",
            time.perf_counter() - start,
        )
    try:
        _notify(progress, "Solving initial tension", 0.15)
        tension = solve_initial_tension(
            inputs,
            materials,
            rtol=rtol,
            atol=atol,
            xtol=xtol_tau,
            cancel_event=cancel_event,
            progress=progress,
        )
        tension_ok = tension.converged or (
            tension.run is not None
            and tension.run.ok
            and tension.residual <= _TENSION_NEAR_TOL
        )
        if not tension_ok or tension.run is None:
            run = tension.run
            advice = (
                "Widen the draw tension, furnace temperature or pressure "
                "settings; the draw is not achievable as requested."
            )
            cap_runs = (
                _solve_capillaries(
                    inputs,
                    materials,
                    run,
                    rtol=rtol,
                    cancel_event=cancel_event,
                )
                if run is not None
                else ()
            )
            if run is None:
                status = SimulationStatus.DIVERGED
            elif run.ok:
                # The ODE completed but the target tension is
                # unreachable: the draw breaks down first.  Classify by
                # the limiting family (raising tau0 -> velocity blow-up,
                # lowering it -> tension loss).
                tau_L = float(run.y_end[0])
                if tau_L < inputs.tension:
                    status = SimulationStatus.VELOCITY_BLOWUP
                else:
                    status = SimulationStatus.TENSION_LOSS
            else:
                status = run.status
            if run is not None and run.ok:
                message = (
                    "Initial tension could not be solved: the target draw "
                    f"tension ({inputs.tension:.4g} N) is unreachable -- "
                    "the draw breaks down first (best tau(L) = "
                    f"{float(run.y_end[0]):.4g} N)."
                )
            else:
                message = (
                    "Initial tension could not be solved: "
                    + (tension.message or "the draw broke down.")
                )
            diagnostics = FailureDiagnostics(
                status=status,
                z_stop=run.z_stop if run is not None else 0.0,
                message=message,
                advice=advice,
            )
            return assemble_simulation_result(
                inputs,
                run if run is not None else _degenerate_jacket_run(inputs),
                cap_runs,
                dz=dz,
                tau0=tension.tau0,
                elapsed_s=time.perf_counter() - start,
                diagnostics=diagnostics,
                status_override=status,
            )
        run = tension.run
        _notify(progress, "Integrating capillaries", 0.75)
        cap_runs = _solve_capillaries(
            inputs,
            materials,
            run,
            rtol=rtol,
            cancel_event=cancel_event,
        )
        # Frozen-draw guard: an ultra-cold furnace clamps the viscosity
        # so high that nothing is drawn (w stays at w0) even though the
        # ODEs integrate cleanly over the full zone.
        caps_ok = all(cap.ok for cap in cap_runs)
        w_end = float(run.y_end[1])
        if caps_ok and (w_end - inputs.w0) <= _NO_DRAW_REL_TOL * inputs.w0:
            _notify(progress, "Simulation finished", 1.0)
            return assemble_simulation_result(
                inputs,
                run,
                cap_runs,
                dz=dz,
                tau0=tension.tau0,
                elapsed_s=time.perf_counter() - start,
                status_override=SimulationStatus.NO_DRAW,
            )
        _notify(progress, "Simulation finished", 1.0)
        return assemble_simulation_result(
            inputs,
            run,
            cap_runs,
            dz=dz,
            tau0=tension.tau0,
            elapsed_s=time.perf_counter() - start,
        )
    except ComputationCancelled:
        return _empty_result(
            inputs,
            SimulationStatus.CANCELLED,
            "Computation cancelled by the user.",
            "No action required.",
            time.perf_counter() - start,
        )
    except Exception as exc:  # noqa: BLE001 - last-resort safety net
        return _empty_result(
            inputs,
            SimulationStatus.DIVERGED,
            f"Unexpected internal error: {exc!r}",
            "Please report this unexpected failure.",
            time.perf_counter() - start,
        )


def _degenerate_jacket_run(
    inputs: SimulationInputs,
) -> JacketRun:
    """A zero-length jacket run used when nothing could be integrated."""
    from src.physics import DenseTrajectory, _ConstantSolution

    y0 = np.zeros(4)
    return JacketRun(
        ok=False,
        status=SimulationStatus.DIVERGED,
        event_name=None,
        z_stop=0.0,
        traj=DenseTrajectory([(0.0, _ConstantSolution(y0))], n_state=4),
        y_end=y0,
        nfev=0,
        used_radau=False,
    )


# --------------------------------------------------------------------------
# Optimization
# --------------------------------------------------------------------------


def run_optimization(
    inputs: SimulationInputs,
    opt: OptimizationInputs,
    *,
    dz: float = DEFAULT_DZ,
    rtol: float = DEFAULT_RTOL,
    cancel_event=None,
    progress: ProgressCallback | None = None,
) -> OptimizationResult:
    """Optimize ``(Tmax, Pcore)`` then each ``DeltaP_i`` to hit the targets.

    Pipeline: coarse (Tmax, Pcore) grid scan (10 degC T steps, low /
    mid / high Pcore) -> bounded TRF ``least_squares`` refinement on the
    residuals ``[(R(L)-Rf)/Rf, (R(L)/r(L) - Rf/rf)/(Rf/rf)]`` -> final
    high-precision tension + jacket solve -> per-ring ``brentq`` on
    ``DeltaP_i`` along the cached trajectory -> final direct simulation.
    """
    start = time.perf_counter()
    try:
        inputs.validate()
        opt.validate(inputs.nb_nested)
    except (InputError, TypeError) as exc:
        return OptimizationResult(
            status=SimulationStatus.INPUT_ERROR,
            targets=None,
            message=f"Invalid inputs: {exc}",
            advice="Fix the highlighted input fields and retry.",
            elapsed_s=time.perf_counter() - start,
        )
    try:
        targets = compute_derived_targets(inputs, opt)
    except TargetError as exc:
        return OptimizationResult(
            status=SimulationStatus.INFEASIBLE,
            targets=None,
            message=f"Impossible targets: {exc}",
            advice="Revise the final-fiber targets (tf, Dcf1, Dcore).",
            elapsed_s=time.perf_counter() - start,
        )
    except (TypeError, ValueError) as exc:
        return OptimizationResult(
            status=SimulationStatus.INPUT_ERROR,
            targets=None,
            message=f"Malformed optimization inputs: {exc}",
            advice="Every numeric field must be a scalar number.",
            elapsed_s=time.perf_counter() - start,
        )
    try:
        materials = MaterialSet.build(inputs)
        materials.validate(inputs)
    except (ExpressionError, TypeError) as exc:
        return OptimizationResult(
            status=SimulationStatus.INPUT_ERROR,
            targets=None,
            message=f"Invalid material expression: {exc}",
            advice="Check the material law formulas.",
            elapsed_s=time.perf_counter() - start,
        )

    L = inputs.L
    Rf = targets.Rf
    ratio_f = targets.Rf / targets.rf
    dJ0 = inputs.delta_J0

    last_tp: tuple[float, float] | None = None

    def make_residual(rtol_inner: float, xtol_inner: float):
        def residual(x):
            nonlocal last_tp
            _check_cancel(cancel_event)
            t_val = float(x[0])
            p_val = float(x[1])
            if math.isfinite(t_val) and math.isfinite(p_val):
                last_tp = (t_val, p_val)
            proc = inputs.with_process(
                Tmax_C=t_val, Pcore=p_val
            )
            tension = solve_initial_tension(
                proc,
                materials,
                rtol=rtol_inner,
                xtol=xtol_inner,
                cancel_event=cancel_event,
            )
            run = tension.run
            if run is None:
                return np.array([-10.0, -10.0])
            xi = 1.0 + (L - run.z_stop) / L
            if run.ok:
                wL = float(run.y_end[1])
                uL = float(run.y_end[2])
                R = math.sqrt(uL / wL)
                rr = math.sqrt(max((uL - dJ0) / wL, 0.0))
                return np.array(
                    [(R - Rf) / Rf, (R / rr - ratio_f) / ratio_f]
                )
            sign = _TP_PENALTY.get(run.status, (-1.0, -1.0))
            return np.array([sign[0] * 10.0 * xi, sign[1] * 10.0 * xi])

        return residual

    try:
        # ---- coarse grid scan ----
        _notify(progress, "Scanning (Tmax, Pcore) grid", 0.05)
        resid_coarse = make_residual(1e-7, 1e-9)
        t_values = list(
            np.arange(
                opt.Tmax_min_C, opt.Tmax_max_C + 1e-9, 10.0
            )
        )
        if not t_values or t_values[-1] < opt.Tmax_max_C - 1e-9:
            t_values.append(opt.Tmax_max_C)
        p_values = [
            opt.Pcore_min,
            0.5 * (opt.Pcore_min + opt.Pcore_max),
            opt.Pcore_max,
        ]
        best_cost = math.inf
        best_x = np.array(
            [0.5 * (opt.Tmax_min_C + opt.Tmax_max_C), p_values[1]]
        )
        grid = [(T, P) for T in t_values for P in p_values]
        for (T, P), r in zip(
            grid, _scan_grid(grid, resid_coarse, cancel_event), strict=True
        ):
            cost = float(r @ r)
            if cost < best_cost:
                best_cost = cost
                best_x = np.array([T, P])

        # ---- TRF refinement ----
        _notify(progress, "Refining (Tmax, Pcore)", 0.35)
        resid_fine = make_residual(1e-8, 1e-10)
        ls = least_squares(
            resid_fine,
            best_x,
            bounds=(
                np.array([opt.Tmax_min_C, opt.Pcore_min]),
                np.array([opt.Tmax_max_C, opt.Pcore_max]),
            ),
            diff_step=np.array([1e-5, 1e-4]),
            xtol=1e-12,
            ftol=1e-14,
            gtol=1e-14,
            max_nfev=80,
        )
        Tmax_star = float(np.clip(ls.x[0], opt.Tmax_min_C, opt.Tmax_max_C))
        Pcore_star = float(
            np.clip(ls.x[1], opt.Pcore_min, opt.Pcore_max)
        )

        # ---- final high-precision tension + jacket solve ----
        _notify(progress, "Final high-precision solve", 0.6)
        final_proc = inputs.with_process(
            Tmax_C=Tmax_star, Pcore=Pcore_star
        )
        tension = solve_initial_tension(
            final_proc,
            materials,
            rtol=rtol,
            xtol=1e-12,
            cancel_event=cancel_event,
        )
        if not tension.converged or tension.run is None:
            return OptimizationResult(
                status=(
                    tension.run.status
                    if tension.run is not None
                    else SimulationStatus.DIVERGED
                ),
                targets=targets,
                Tmax_C=Tmax_star,
                Pcore=Pcore_star,
                tau0=tension.tau0,
                message=(
                    "The (Tmax, Pcore) optimum found by the scan could not "
                    "be drawn: " + tension.message
                ),
                advice=(
                    "Widen the (Tmax, Pcore) search window or revise the "
                    "targets."
                ),
                elapsed_s=time.perf_counter() - start,
            )
        run = tension.run

        # ---- per-ring DeltaP recovery along the cached trajectory ----
        deltas: list[float] = []
        p_below = Pcore_star
        for i in range(inputs.nb_nested):
            _check_cancel(cancel_event)
            lo = opt.Pcap_min[i] - p_below
            hi = opt.Pcap_max[i] - p_below
            sol = solve_capillary_delta_p(
                run,
                final_proc,
                materials,
                i,
                targets.Rcf_rings[i],
                dP_range=(lo, hi),
                rtol=rtol,
                cancel_event=cancel_event,
                strict_bounds=True,
            )
            if not sol.converged:
                deltas_attempted = list(deltas)
                if math.isfinite(sol.delta_p):
                    deltas_attempted.append(sol.delta_p)
                return OptimizationResult(
                    status=SimulationStatus.INFEASIBLE,
                    targets=targets,
                    Tmax_C=Tmax_star,
                    Pcore=Pcore_star,
                    Pcap=_pcap(Pcore_star, deltas_attempted),
                    DeltaP=tuple(deltas_attempted),
                    tau0=tension.tau0,
                    cost=None,
                    message=sol.message,
                    advice=(
                        "Widen the capillary pressure windows or revise "
                        "the ring targets."
                    ),
                    elapsed_s=time.perf_counter() - start,
                )
            deltas.append(sol.delta_p)
            p_below += sol.delta_p
        Pcap = _pcap(Pcore_star, deltas)

        # ---- final direct simulation at the optimum ----
        _notify(progress, "Final simulation", 0.85)
        final_inputs = final_proc.with_process(Pcap=Pcap)
        sim = run_direct_simulation(
            final_inputs,
            dz=dz,
            rtol=rtol,
            cancel_event=cancel_event,
        )
        status, message, advice, cost = _grade(sim, targets)
        _notify(progress, "Optimization finished", 1.0)
        return OptimizationResult(
            status=status,
            targets=targets,
            Tmax_C=Tmax_star,
            Pcore=Pcore_star,
            Pcap=Pcap,
            DeltaP=tuple(deltas),
            tau0=sim.tau0,
            cost=cost,
            result=sim,
            message=message,
            advice=advice,
            elapsed_s=time.perf_counter() - start,
        )
    except ComputationCancelled:
        return OptimizationResult(
            status=SimulationStatus.CANCELLED,
            targets=targets,
            message="Optimization cancelled by the user.",
            advice="No action required.",
            elapsed_s=time.perf_counter() - start,
        )
    except Exception as exc:  # noqa: BLE001 - last-resort safety net
        return OptimizationResult(
            status=SimulationStatus.DIVERGED,
            targets=targets,
            Tmax_C=last_tp[0] if last_tp is not None else 0.0,
            Pcore=last_tp[1] if last_tp is not None else 0.0,
            message=f"Unexpected internal error: {exc!r}",
            advice="Please report this unexpected failure.",
            elapsed_s=time.perf_counter() - start,
        )


def _scan_grid(
    points: Sequence[Sequence[float]],
    residual,
    cancel_event,
    max_workers: int = 4,
) -> list[np.ndarray]:
    """Evaluate the coarse-grid residual in parallel worker threads.

    ``solve_ivp`` releases the GIL inside its compiled kernels, so a
    small thread pool overlaps the per-point tension solves.  A set
    ``cancel_event`` propagates as :class:`ComputationCancelled` from
    the first failed worker (the others abort on their next check).
    """
    points = list(points)
    if not points:
        return []
    _check_cancel(cancel_event)
    if len(points) < 2 * max_workers:
        return [residual(p) for p in points]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(residual, points))


def _pcap(pcore: float, deltas: Sequence[float]) -> tuple[float, ...]:
    out = []
    acc = pcore
    for d in deltas:
        acc += d
        out.append(acc)
    return tuple(out)


def _grade(
    sim: SimulationResult, targets: DerivedTargets
) -> tuple[SimulationStatus, str, str, float | None]:
    """Grade the final simulation against the optimization targets."""
    if not sim.ok or len(sim.z) == 0:
        diag = sim.diagnostics
        return (
            sim.status,
            diag.message if diag else "The final draw failed.",
            diag.advice if diag else "No action required.",
            None,
        )
    R_end = float(sim.R[-1])
    r_end = float(sim.r[-1])
    w_end = float(sim.w[-1])
    errors = {
        "Rf": abs(R_end - targets.Rf) / targets.Rf,
        "rf": abs(r_end - targets.rf) / targets.rf,
        "wf": abs(w_end - targets.wf) / targets.wf,
    }
    for i, (Rcf_i, rcf_i) in enumerate(targets.ring_targets):
        Rc_end = float(sim.Rc[i][-1])
        rc_end = float(sim.rc[i][-1])
        errors[f"Rcf{i + 1}"] = abs(Rc_end - Rcf_i) / Rcf_i
        errors[f"rcf{i + 1}"] = abs(rc_end - rcf_i) / rcf_i
    worst = max(errors.values())
    cost = worst**2
    if worst <= 1e-5:
        return (
            SimulationStatus.SUCCESS,
            (
                "Optimization converged: all targets reached within "
                f"{worst:.2e} relative error."
            ),
            "Apply the solution or export the results.",
            cost,
        )
    return (
        SimulationStatus.INFEASIBLE,
        (
            "The optimizer did not reach the targets (worst relative "
            f"error {worst:.2e})."
        ),
        (
            "Widen the (Tmax, Pcore, Pcap) search windows or revise the "
            "final-fiber targets."
        ),
        cost,
    )


# --------------------------------------------------------------------------
# Ambient-pressure stack -> cane drawing & 1D sweep
# --------------------------------------------------------------------------


def compute_cane_scaling_profiles(
    result: SimulationResult,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Axial ``(S_stack(z), S_ie_st(z), (S_ce_st_1(z), ...))`` from an ODE run.

    Single canonical extractor shared by the cane-draw solver and axial plots:

    * ``S_stack(z) = sqrt(w(z) / w0)``
    * ``S_ie_st(z) = S_stack(z) * (r(z) / r0)``
    * ``S_ce_st,i(z) = S_stack(z) * (rc_i(z) / rc0_i)``
    """
    inp = result.inputs
    w_arr = np.asarray(result.w, dtype=float)
    r_arr = np.asarray(result.r, dtype=float)
    s_stack = np.sqrt(np.maximum(w_arr / inp.w0, 0.0))
    s_ie = s_stack * (r_arr / inp.r0)
    s_ce = tuple(
        s_stack * (np.asarray(rc_i, dtype=float) / ring.rc0)
        for rc_i, ring in zip(result.rc, inp.rings, strict=True)
    )
    return s_stack, s_ie, s_ce


def _ambient_cane_inputs(
    inputs: SimulationInputs, tmax_c: float | None = None
) -> SimulationInputs:
    """Return a copy with pressures hard-locked to ambient ``0 Pa``."""
    kw: dict = {
        "Pcore": 0.0,
        "Pcap": (0.0,) * len(inputs.rings),
    }
    if tmax_c is not None:
        kw["Tmax_C"] = float(tmax_c)
    return inputs.with_process(**kw)


def _select_cane_bracket(
    t_grid: np.ndarray,
    evaluations: list[tuple[float, float | None, SimulationStatus]],
) -> tuple[float, float] | None:
    """Pick the tightest sign-change bracket ``[T_lo, T_hi]`` on ``t_grid``."""
    candidates: list[tuple[int, float, float, float]] = []
    for k in range(len(t_grid) - 1):
        f_lo, s_lo, _ = evaluations[k]
        f_hi, s_hi, _ = evaluations[k + 1]
        if f_lo <= 0.0 <= f_hi:
            valid_count = int(s_lo is not None) + int(s_hi is not None)
            span = float(t_grid[k + 1] - t_grid[k])
            score = abs(f_lo) + abs(f_hi)
            candidates.append((-valid_count, span, score, float(k)))
    if not candidates:
        return None
    candidates.sort()
    k_best = int(candidates[0][3])
    return float(t_grid[k_best]), float(t_grid[k_best + 1])


def _infeasible_cane_advice(
    s_target: float,
    t_min: float,
    t_max: float,
    evaluations: list[tuple[float, float | None, SimulationStatus]],
) -> tuple[str, str]:
    """Generate directional advice when ``S_stack_target`` is unbracketed."""
    finite_s = [s for _, s, _st in evaluations if s is not None]
    residuals = [f for f, _, _ in evaluations]
    if residuals and residuals[0] > 0.0:
        best_s = min(finite_s) if finite_s else math.inf
        s_txt = f"{best_s:.4g}" if math.isfinite(best_s) else "blow-up"
        msg = (
            f"Minimum temperature Tmax_min = {t_min:.1f} C already exceeded "
            f"target S_stack = {s_target:.4g} (lowest S_stack = {s_txt})."
        )
        return (
            msg,
            "Lower Tmax min, reduce draw tension, or raise target S_stack.",
        )
    if all(f < 0.0 for f in residuals):
        best_s = max(finite_s) if finite_s else 1.0
        msg = (
            f"Target S_stack = {s_target:.4g} was not reached inside "
            f"[{t_min:.1f}, {t_max:.1f}] C (highest S_stack = {best_s:.4g})."
        )
        return (
            msg,
            "Raise Tmax max, increase draw tension, or lower target S_stack.",
        )
    msg = (
        f"No monotone sign-change bracket found for S_stack = {s_target:.4g} "
        f"inside [{t_min:.1f}, {t_max:.1f}] C."
    )
    return (
        msg,
        "Adjust the Tmax search window or draw tension and retry.",
    )


def _solve_cane_tmax_1d(
    base_inputs: SimulationInputs,
    materials: MaterialSet,
    s_target: float,
    t_min: float,
    t_max: float,
    *,
    warm_Tmax_C: float | None = None,
    warm_half_width_C: float = 35.0,
    pcore_fn: Callable[[float], float] | None = None,
    cancel_event=None,
    progress: ProgressCallback | None = None,
) -> tuple[bool, float, str, str]:
    """1D scan + Brent root-find of ``Tmax*`` hitting ``S_stack == s_target``."""
    L = base_inputs.L

    def eval_point(
        t_val: float, rtol_inner: float, xtol_inner: float
    ) -> tuple[float, float | None, SimulationStatus]:
        _check_cancel(cancel_event)
        proc = base_inputs.with_process(Tmax_C=float(t_val))
        tension = solve_initial_tension(
            proc,
            materials,
            rtol=rtol_inner,
            xtol=xtol_inner,
            pcore_fn=pcore_fn,
            cancel_event=cancel_event,
        )
        run = tension.run
        if run is None:
            return (+20.0, None, SimulationStatus.DIVERGED)
        tension_ok = tension.converged or (
            run.ok and tension.residual <= _TENSION_NEAR_TOL
        )
        if run.ok and tension_ok:
            wL = float(run.y_end[1])
            s_val = math.sqrt(max(wL / base_inputs.w0, 0.0))
            if (wL - base_inputs.w0) <= _NO_DRAW_REL_TOL * base_inputs.w0:
                return (
                    (1.0 - s_target) / s_target,
                    s_val,
                    SimulationStatus.NO_DRAW,
                )
            return (
                (s_val - s_target) / s_target,
                s_val,
                SimulationStatus.SUCCESS,
            )
        xi = 1.0 + (L - run.z_stop) / L if L > 0.0 else 2.0
        if run.ok:
            tau_L = float(run.y_end[0])
            if tau_L < base_inputs.tension:
                return (+10.0 * xi, None, SimulationStatus.VELOCITY_BLOWUP)
            return (-10.0 * xi, None, SimulationStatus.TENSION_LOSS)
        if run.status in _TENSION_NEGATIVE:
            return (-10.0 * xi, None, run.status)
        return (+10.0 * xi, None, run.status)

    bracket: tuple[float, float] | None = None
    if (
        warm_Tmax_C is not None
        and math.isfinite(warm_Tmax_C)
        and t_min < warm_Tmax_C < t_max
    ):
        for half_w in (
            (float(warm_half_width_C), 35.0)
            if warm_half_width_C < 35.0
            else (float(warm_half_width_C),)
        ):
            w_lo = max(t_min, float(warm_Tmax_C) - half_w)
            w_hi = min(t_max, float(warm_Tmax_C) + half_w)
            if w_hi > w_lo:
                f_lo, _, _ = eval_point(w_lo, 1e-7, 1e-9)
                f_hi, _, _ = eval_point(w_hi, 1e-7, 1e-9)
                if f_lo <= 0.0 <= f_hi:
                    bracket = (w_lo, w_hi)
                    break

    if bracket is None:
        _notify(progress, "Scanning Tmax window", 0.1)
        n_grid = max(7, min(11, math.ceil((t_max - t_min) / 60.0) + 1))
        t_grid = np.linspace(t_min, t_max, n_grid)
        evals: list[tuple[float, float | None, SimulationStatus]] = []
        for start_i in range(0, len(t_grid), 4):
            chunk = t_grid[start_i : start_i + 4]
            evals.extend(
                _scan_grid(
                    chunk,
                    lambda t: eval_point(float(t), 1e-6, 1e-7),
                    cancel_event,
                )
            )
            bracket = _select_cane_bracket(t_grid[: len(evals)], evals)
            if bracket is not None:
                break
        if bracket is None:
            msg, adv = _infeasible_cane_advice(s_target, t_min, t_max, evals)
            return False, math.nan, msg, adv

    _notify(progress, "Refining Tmax (Brent)", 0.4)

    def f_brent(t_val: float) -> float:
        val, _, _ = eval_point(t_val, 1e-7, 1e-9)
        return val

    tmax_star = float(
        brentq(f_brent, bracket[0], bracket[1], xtol=1e-4, maxiter=60)
    )
    return True, tmax_star, "", ""


def _solve_sealed_core_state(
    base_inputs: SimulationInputs,
    materials: MaterialSet,
    s_target: float,
    t_min: float,
    t_max: float,
    tmax_0: float,
    *,
    rtol: float,
    cancel_event=None,
) -> tuple[bool, float, float, TensionSolution | None, str]:
    """Solve ``(Tmax*, Pcore*)`` hitting ``S_stack == s_target`` and ``S_ie == 1``."""
    L = base_inputs.L
    dJ0 = base_inputs.delta_J0
    gamma_mid = materials.gamma(tmax_0 + 273.15)
    r_mid = base_inputs.r0 / math.sqrt(s_target)
    R_mid = base_inputs.R0 / math.sqrt(s_target)
    p_laplace = gamma_mid * (r_mid + R_mid) / max(r_mid * R_mid, 1e-18)
    p_guess = min(max(p_laplace, 50.0), 2e4)
    p_hi = max(5e4, 20.0 * p_guess)

    def res_2d(x: np.ndarray) -> np.ndarray:
        _check_cancel(cancel_event)
        t_c = float(x[0])
        p_pa = float(x[1])
        proc = base_inputs.with_process(Tmax_C=t_c, Pcore=p_pa)
        tens = solve_initial_tension(
            proc, materials, rtol=1e-7, xtol=1e-9, cancel_event=cancel_event
        )
        run = tens.run
        if run is None:
            return np.array([-10.0, -10.0])
        xi = 1.0 + (L - run.z_stop) / L if L > 0.0 else 2.0
        if run.ok:
            wL = float(run.y_end[1])
            uL = float(run.y_end[2])
            s_st = math.sqrt(max(wL / base_inputs.w0, 0.0))
            rL = math.sqrt(max((uL - dJ0) / max(wL, 1e-30), 0.0))
            s_ie = s_st * (rL / base_inputs.r0)
            return np.array([(s_st - s_target) / s_target, s_ie - 1.0])
        sign = _TP_PENALTY.get(run.status, (-1.0, -1.0))
        return np.array([sign[0] * 10.0 * xi, sign[1] * 10.0 * xi])

    ls = least_squares(
        res_2d,
        np.array([tmax_0, p_guess], dtype=float),
        bounds=(np.array([t_min, 0.0]), np.array([t_max, p_hi])),
        x_scale=np.array([50.0, max(p_guess, 100.0)]),
        diff_step=np.array([1e-5, 1e-4]),
        ftol=1e-11,
        xtol=1e-11,
        gtol=1e-11,
        max_nfev=35,
    )
    tmax_star = float(np.clip(ls.x[0], t_min, t_max))
    pcore_star = float(np.clip(ls.x[1], 0.0, p_hi))
    proc_star = base_inputs.with_process(Tmax_C=tmax_star, Pcore=pcore_star)
    tens_star = solve_initial_tension(
        proc_star, materials, rtol=rtol, xtol=1e-12, cancel_event=cancel_event
    )
    if (
        tens_star.run is None
        or not tens_star.run.ok
        or not (tens_star.converged or tens_star.residual <= _TENSION_NEAR_TOL)
    ):
        return (
            False,
            tmax_star,
            pcore_star,
            tens_star,
            "Sealed-core (Tmax, Pcore) solve did not produce a valid trajectory.",
        )
    wL = float(tens_star.run.y_end[1])
    uL = float(tens_star.run.y_end[2])
    s_st = math.sqrt(max(wL / base_inputs.w0, 0.0))
    rL = math.sqrt(max((uL - dJ0) / max(wL, 1e-30), 0.0))
    s_ie = s_st * (rL / base_inputs.r0)
    if abs(s_st - s_target) / s_target > 1e-4 or abs(s_ie - 1.0) > 1e-4:
        return (
            False,
            tmax_star,
            pcore_star,
            tens_star,
            (
                f"Sealed-core solve landed at S_stack = {s_st:.5g}, "
                f"S_ie,st = {s_ie:.5g} (target {s_target:.5g}, 1.0)."
            ),
        )
    return True, tmax_star, pcore_star, tens_star, ""


def _solve_ring0_sealed_against_pcore_fn(
    jacket_run: JacketRun,
    proc: SimulationInputs,
    materials: MaterialSet,
    p_core_fn: Callable[[float], float],
    *,
    rtol: float,
    cancel_event=None,
) -> tuple[bool, float]:
    """Find constant ``p1*`` so ring 1 hits ``S_ce = 1`` against ``p_core(z)``."""
    ring0 = proc.rings[0]
    wL = float(jacket_run.y_end[1])
    Rc_target = math.sqrt(ring0.Rc0**2 * proc.w0 / max(wL, 1e-30))
    L = proc.L

    def eval_p1(p1_val: float) -> float:
        _check_cancel(cancel_event)

        def dp_fn(z: float) -> float:
            return p1_val - float(p_core_fn(z))

        model = CapillaryModel(
            proc,
            materials,
            0,
            0.0,
            jacket_run.traj,
            jacket_run.z_stop,
            dp_fn=dp_fn,
        )
        run = solve_capillary(model, rtol=rtol, cancel_event=cancel_event)
        if run.ok:
            Rc_end = math.sqrt(max(run.uc_end / wL, 0.0))
            return (Rc_end - Rc_target) / Rc_target
        xi = 1.0 + (L - run.z_stop) / L if L > 0.0 else 2.0
        if run.status == SimulationStatus.CAPILLARY_COLLAPSE:
            return -10.0 * xi
        return +10.0 * xi

    p_lo = -100.0
    p_hi = max(float(p_core_fn(0.0)) + 500.0, 500.0)
    f_lo = eval_p1(p_lo)
    f_hi = eval_p1(p_hi)
    for _ in range(25):
        if f_lo <= 0.0 <= f_hi:
            break
        if f_hi < 0.0:
            p_hi *= 2.5
            f_hi = eval_p1(p_hi)
        elif f_lo > 0.0:
            p_lo -= 500.0
            f_lo = eval_p1(p_lo)
        else:
            break
    if not (f_lo <= 0.0 <= f_hi):
        return False, max(p_hi, 0.0)
    p1_star = float(brentq(eval_p1, p_lo, p_hi, xtol=1e-6, maxiter=80))
    return True, p1_star


def _solve_sealed_capillary_pressures(
    jacket_run: JacketRun,
    proc: SimulationInputs,
    materials: MaterialSet,
    p_core_val_or_fn: float | Callable[[float], float],
    *,
    rtol: float,
    cancel_event=None,
) -> tuple[bool, tuple[float, ...], str]:
    """Solve exact constant gauge pressures ``p_i*`` yielding ``S_ce,st,i = 1.0``."""
    wL = float(jacket_run.y_end[1])
    p_sealed: list[float] = []
    p_core_callable = callable(p_core_val_or_fn)
    p_below = 0.0 if p_core_callable else float(p_core_val_or_fn)

    for i, ring in enumerate(proc.rings):
        _check_cancel(cancel_event)
        if i == 0 and p_core_callable:
            ok0, p1_star = _solve_ring0_sealed_against_pcore_fn(
                jacket_run,
                proc,
                materials,
                p_core_val_or_fn,
                rtol=rtol,
                cancel_event=cancel_event,
            )
            if not ok0:
                return (
                    False,
                    tuple(p_sealed),
                    "Failed to bracket sealed equilibrium pressure for ring 1.",
                )
            p_sealed.append(p1_star)
            p_below = p1_star
            continue

        Rc_target = math.sqrt(ring.Rc0**2 * proc.w0 / max(wL, 1e-30))
        sol = solve_capillary_delta_p(
            jacket_run,
            proc,
            materials,
            i,
            Rc_target,
            dP_range=(-100.0, 2e5),
            rtol=rtol,
            cancel_event=cancel_event,
        )
        if not sol.converged:
            return (
                False,
                tuple(p_sealed),
                f"Failed to solve sealed pressure for ring {i + 1}: {sol.message}",
            )
        p_below = p_below + float(sol.delta_p)
        p_sealed.append(p_below)
    return True, tuple(p_sealed), ""


def _laplace_capillary_scales(
    proc: SimulationInputs,
    materials: MaterialSet,
    s_stack: float,
    p_core_base: float,
) -> tuple[float, ...]:
    """Analytical Laplace fallback pressure scales [Pa] for top-blocked BVP."""
    t_ref = proc.Tmax_C + 273.15
    acc = max(p_core_base, 0.0)
    scales: list[float] = []
    for i, ring in enumerate(proc.rings):
        gam = materials.rings[i].gamma(t_ref)
        r_m = ring.rc0 / math.sqrt(max(s_stack, 1.0))
        R_m = ring.Rc0 / math.sqrt(max(s_stack, 1.0))
        dp_est = gam * (r_m + R_m) / max(r_m * R_m, 1e-18)
        acc += max(dp_est, 50.0)
        scales.append(acc)
    return tuple(scales)


def _solve_cane_capillaries_for_bc(
    cap_bc: ChannelTopBC,
    jacket_run: JacketRun,
    proc: SimulationInputs,
    materials: MaterialSet,
    cane_cfg: CaneDrawInputs,
    p_core_val_or_fn: float | Callable[[float | np.ndarray], float | np.ndarray],
    *,
    rtol: float,
    cancel_event=None,
) -> tuple[
    bool,
    SimulationStatus,
    tuple[CapillaryRun, ...],
    tuple[Callable[[np.ndarray], np.ndarray], ...],
    tuple[float, ...],
    tuple[float, ...],
    str,
    str,
    int | None,
]:
    """Solve capillaries along ``jacket_run`` for the chosen ``cap_bc``."""
    nb = proc.nb_nested
    p_core_callable = callable(p_core_val_or_fn)

    def _const_fn(val: float) -> Callable[[np.ndarray], np.ndarray]:
        v = float(val)

        def _f(z_arr: np.ndarray) -> np.ndarray:
            return np.full_like(np.asarray(z_arr, dtype=float), v, dtype=float)

        return _f

    if cap_bc == ChannelTopBC.OPEN:
        runs: list[CapillaryRun] = []
        for i in range(nb):
            if i == 0 and p_core_callable:
                def _dp0(z: float) -> float:
                    return -float(p_core_val_or_fn(z))

                model = CapillaryModel(
                    proc,
                    materials,
                    0,
                    0.0,
                    jacket_run.traj,
                    jacket_run.z_stop,
                    dp_fn=_dp0,
                )
            else:
                dp_i = -float(p_core_val_or_fn) if i == 0 else 0.0
                model = CapillaryModel(
                    proc,
                    materials,
                    i,
                    dp_i,
                    jacket_run.traj,
                    jacket_run.z_stop,
                )
            runs.append(
                solve_capillary(model, rtol=rtol, cancel_event=cancel_event)
            )
        p_fns = tuple(_const_fn(0.0) for _ in range(nb))
        zeros = (0.0,) * nb
        for i, cap in enumerate(runs):
            if not cap.ok:
                return (
                    False,
                    cap.status,
                    tuple(runs),
                    p_fns,
                    zeros,
                    zeros,
                    cap.message
                    or f"Capillary ring {i + 1} failed ({cap.status.value}).",
                    (
                        "Increase draw tension, lower target S_stack, or seal "
                        "the capillary top end."
                    ),
                    i + 1,
                )
        return (
            True,
            SimulationStatus.SUCCESS,
            tuple(runs),
            p_fns,
            zeros,
            zeros,
            "",
            "",
            None,
        )

    if cap_bc == ChannelTopBC.BOTH_SEALED:
        ok_s, p_sealed, msg_s = _solve_sealed_capillary_pressures(
            jacket_run,
            proc,
            materials,
            p_core_val_or_fn,
            rtol=rtol,
            cancel_event=cancel_event,
        )
        if not ok_s:
            return (
                False,
                SimulationStatus.INFEASIBLE,
                (),
                (),
                (),
                (),
                msg_s,
                "Check stack geometry, tension, or Tmax bounds.",
                None,
            )
        runs = []
        for i in range(nb):
            if i == 0 and p_core_callable:
                p0_s = float(p_sealed[0])

                def _dp_s0(z: float, p_val: float = p0_s) -> float:
                    return p_val - float(p_core_val_or_fn(z))

                model = CapillaryModel(
                    proc,
                    materials,
                    0,
                    0.0,
                    jacket_run.traj,
                    jacket_run.z_stop,
                    dp_fn=_dp_s0,
                )
            else:
                p_out = (
                    float(p_core_val_or_fn)
                    if i == 0
                    else float(p_sealed[i - 1])
                )
                model = CapillaryModel(
                    proc,
                    materials,
                    i,
                    float(p_sealed[i]) - p_out,
                    jacket_run.traj,
                    jacket_run.z_stop,
                )
            runs.append(
                solve_capillary(model, rtol=rtol, cancel_event=cancel_event)
            )
        p_fns = tuple(_const_fn(p) for p in p_sealed)
        for i, cap in enumerate(runs):
            if not cap.ok:
                return (
                    False,
                    cap.status,
                    tuple(runs),
                    p_fns,
                    p_sealed,
                    p_sealed,
                    cap.message or f"Sealed capillary ring {i + 1} failed.",
                    "Check stack geometry or draw tension.",
                    i + 1,
                )
        return (
            True,
            SimulationStatus.SUCCESS,
            tuple(runs),
            p_fns,
            p_sealed,
            p_sealed,
            "",
            "",
            None,
        )

    # TOP_BLOCKED: compute exact sealed scales as natural normalization, then BVP.
    wL = float(jacket_run.y_end[1])
    s_stack = math.sqrt(max(wL / proc.w0, 1.0))
    p_core_base = (
        float(p_core_val_or_fn(0.0))
        if p_core_callable
        else float(p_core_val_or_fn)
    )
    ok_sc, p_scales, _ = _solve_sealed_capillary_pressures(
        jacket_run,
        proc,
        materials,
        p_core_val_or_fn,
        rtol=max(rtol, 1e-7),
        cancel_event=cancel_event,
    )
    if not ok_sc or len(p_scales) != nb:
        p_scales = _laplace_capillary_scales(
            proc, materials, s_stack, p_core_base
        )

    bvp_run = solve_capillaries_top_blocked(
        jacket_run,
        proc,
        materials,
        cane_cfg.L_cane,
        p_scales,
        p_core_fn=p_core_val_or_fn,
        cancel_event=cancel_event,
    )
    if not bvp_run.ok:
        return (
            False,
            bvp_run.status,
            bvp_run.capillary_runs,
            bvp_run.p_cap_fns,
            bvp_run.P_cap_0,
            bvp_run.P_cap_L,
            bvp_run.message,
            (
                "Adjust hanging cane length L_cane, draw tension, or "
                "switch top-end boundary conditions."
            ),
            bvp_run.ring,
        )
    return (
        True,
        SimulationStatus.SUCCESS,
        bvp_run.capillary_runs,
        bvp_run.p_cap_fns,
        bvp_run.P_cap_0,
        bvp_run.P_cap_L,
        "",
        "",
        None,
    )


def run_cane_draw(
    inputs: SimulationInputs,
    cane_cfg: CaneDrawInputs,
    *,
    dz: float = DEFAULT_DZ,
    rtol: float = DEFAULT_RTOL,
    warm_Tmax_C: float | None = None,
    cancel_event=None,
    progress: ProgressCallback | None = None,
) -> CaneDrawResult:
    """Solve Stage-1 cane drawing ``Tmax*`` and internal self-pressurization.

    Supports all 9 combinations of ``(cane_cfg.core_bc, cane_cfg.cap_bc)`` in
    ``{OPEN, TOP_BLOCKED, BOTH_SEALED}``.  Caller-supplied ``Pcore``/``Pcap``
    values are ignored (pressures are determined solely by the physical
    top-end boundary conditions).  Returns structured diagnostics on invalid
    inputs, infeasibility, collapse, or cancellation without raising.
    """
    start = time.perf_counter()
    try:
        if not isinstance(inputs, SimulationInputs):
            raise InputError("inputs must be a SimulationInputs instance.")
        if not isinstance(cane_cfg, CaneDrawInputs):
            raise InputError("cane_cfg must be a CaneDrawInputs instance.")
        cane_cfg.validate()
        base_inputs = _ambient_cane_inputs(inputs)
        base_inputs.validate()
        materials = MaterialSet.build(base_inputs)
        materials.validate(base_inputs)
    except (InputError, ExpressionError, TypeError, ValueError) as exc:
        return CaneDrawResult(
            status=SimulationStatus.INPUT_ERROR,
            S_stack_target=getattr(cane_cfg, "S_stack_target", math.nan),
            message=f"Invalid cane drawing inputs: {exc}",
            advice="Fix the highlighted stack/process fields and retry.",
            elapsed_s=time.perf_counter() - start,
        )

    s_target = float(cane_cfg.S_stack_target)
    t_min = float(cane_cfg.Tmax_min_C)
    t_max = float(cane_cfg.Tmax_max_C)
    core_bc = cane_cfg.core_bc
    cap_bc = cane_cfg.cap_bc

    try:
        # ---- Stage 1: ambient 1D Brent Tmax_0 (warm-start for sealed/blocked) ----
        ok_t0, tmax_star, msg_t0, adv_t0 = _solve_cane_tmax_1d(
            base_inputs,
            materials,
            s_target,
            t_min,
            t_max,
            warm_Tmax_C=warm_Tmax_C,
            cancel_event=cancel_event,
            progress=progress,
        )
        if not ok_t0:
            return CaneDrawResult(
                status=SimulationStatus.INFEASIBLE,
                S_stack_target=s_target,
                message=msg_t0,
                advice=adv_t0,
                elapsed_s=time.perf_counter() - start,
            )

        # ---- Stage 2: solve jacket + core pressure for core_bc ----
        p_core_0 = 0.0
        p_core_L = 0.0
        p_core_val_or_fn: float | Callable = 0.0

        if core_bc == ChannelTopBC.OPEN:
            _notify(progress, "Integrating cane trajectory", 0.65)
            proc = base_inputs.with_process(Tmax_C=tmax_star, Pcore=0.0)
            tension = solve_initial_tension(
                proc, materials, rtol=rtol, xtol=1e-12, cancel_event=cancel_event
            )
            if tension.run is None or not tension.run.ok:
                run_j = tension.run
                return CaneDrawResult(
                    status=(
                        run_j.status if run_j is not None else SimulationStatus.DIVERGED
                    ),
                    S_stack_target=s_target,
                    Tmax_C=tmax_star,
                    tau0=tension.tau0,
                    message=tension.message or "Final jacket solve failed.",
                    advice="Adjust draw tension, Tmax window, or stack dimensions.",
                    elapsed_s=time.perf_counter() - start,
                )
            jacket_run = tension.run
            cap_out = _solve_cane_capillaries_for_bc(
                cap_bc,
                jacket_run,
                proc,
                materials,
                cane_cfg,
                0.0,
                rtol=rtol,
                cancel_event=cancel_event,
            )
        elif core_bc == ChannelTopBC.BOTH_SEALED:
            _notify(progress, "Solving sealed core (Tmax, Pcore)", 0.55)
            ok_sc, tmax_star, pcore_star, tension, msg_sc = (
                _solve_sealed_core_state(
                    base_inputs,
                    materials,
                    s_target,
                    t_min,
                    t_max,
                    tmax_star,
                    rtol=rtol,
                    cancel_event=cancel_event,
                )
            )
            if not ok_sc or tension is None or tension.run is None:
                return CaneDrawResult(
                    status=SimulationStatus.INFEASIBLE,
                    S_stack_target=s_target,
                    Tmax_C=tmax_star,
                    P_core_0=pcore_star,
                    P_core_L=pcore_star,
                    message=msg_sc,
                    advice="Widen Tmax bounds or adjust draw tension / stack geometry.",
                    elapsed_s=time.perf_counter() - start,
                )
            proc = base_inputs.with_process(Tmax_C=tmax_star, Pcore=pcore_star)
            jacket_run = tension.run
            p_core_0 = pcore_star
            p_core_L = pcore_star
            p_core_val_or_fn = pcore_star
            _notify(progress, "Solving capillaries", 0.75)
            cap_out = _solve_cane_capillaries_for_bc(
                cap_bc,
                jacket_run,
                proc,
                materials,
                cane_cfg,
                pcore_star,
                rtol=rtol,
                cancel_event=cancel_event,
            )
        else:
            # core_bc == ChannelTopBC.TOP_BLOCKED: Picard loop coupling
            # Jacket(p_core(z)) <-> Core BVP <-> Capillaries(cap_bc).
            _notify(progress, "Coupling top-blocked core & capillaries", 0.55)
            proc = base_inputs.with_process(Tmax_C=tmax_star, Pcore=0.0)
            tension = solve_initial_tension(
                proc, materials, rtol=rtol, xtol=1e-12, cancel_event=cancel_event
            )
            if tension.run is None or not tension.run.ok:
                run_j = tension.run
                return CaneDrawResult(
                    status=(
                        run_j.status if run_j is not None else SimulationStatus.DIVERGED
                    ),
                    S_stack_target=s_target,
                    Tmax_C=tmax_star,
                    tau0=tension.tau0,
                    message=tension.message or "Initial jacket solve failed.",
                    advice="Adjust draw tension, Tmax window, or stack dimensions.",
                    elapsed_s=time.perf_counter() - start,
                )
            jacket_run = tension.run
            cap_out = _solve_cane_capillaries_for_bc(
                cap_bc,
                jacket_run,
                proc,
                materials,
                cane_cfg,
                0.0,
                rtol=max(rtol, 1e-7),
                cancel_event=cancel_event,
            )

            gamma_mid = materials.gamma(tmax_star + 273.15)
            r_mid = base_inputs.r0 / math.sqrt(s_target)
            R_mid = base_inputs.R0 / math.sqrt(s_target)
            p_core_scale = max(
                gamma_mid * (r_mid + R_mid) / max(r_mid * R_mid, 1e-18), 50.0
            )
            prev_p0 = math.inf
            prev_tmax = tmax_star
            core_run = None

            for picard_it in range(6):
                _check_cancel(cancel_event)
                cap_runs_curr = cap_out[2]
                if cap_runs_curr and cap_runs_curr[0].ok:
                    cap0_traj = cap_runs_curr[0].traj
                    j_traj = jacket_run.traj

                    def _rc1_fn(
                        zm: np.ndarray,
                        c_tr=cap0_traj,
                        j_tr=j_traj,
                    ) -> np.ndarray:
                        w_z = np.maximum(j_tr(zm)[1], 1e-12 * base_inputs.w0)
                        uc_z = c_tr(zm)[0]
                        return np.sqrt(np.maximum(uc_z / w_z, 0.0))

                else:
                    j_traj = jacket_run.traj
                    rc0_val = base_inputs.rings[0].Rc0

                    def _rc1_fn(
                        zm: np.ndarray, j_tr=j_traj, rc0_v: float = rc0_val
                    ) -> np.ndarray:
                        w_z = np.maximum(j_tr(zm)[1], 1e-12 * base_inputs.w0)
                        return rc0_v * np.sqrt(base_inputs.w0 / w_z)

                core_run = solve_core_top_blocked(
                    jacket_run,
                    proc,
                    _rc1_fn,
                    cane_cfg.L_cane,
                    p_scale=p_core_scale,
                    cancel_event=cancel_event,
                )
                if not core_run.ok:
                    return CaneDrawResult(
                        status=SimulationStatus.DIVERGED,
                        S_stack_target=s_target,
                        Tmax_C=tmax_star,
                        message=core_run.message,
                        advice="Adjust hanging cane length L_cane or stack geometry.",
                        elapsed_s=time.perf_counter() - start,
                    )
                p_core_0 = core_run.P_core_0
                p_core_L = core_run.P_core_L
                p_core_val_or_fn = core_run.p_fn

                if (
                    picard_it >= 1
                    and abs(p_core_0 - prev_p0) <= 1e-2
                    and abs(tmax_star - prev_tmax) <= 1e-3
                ):
                    break
                prev_p0 = p_core_0
                prev_tmax = tmax_star

                ok_tp, tmax_new, msg_tp, adv_tp = _solve_cane_tmax_1d(
                    base_inputs,
                    materials,
                    s_target,
                    t_min,
                    t_max,
                    warm_Tmax_C=tmax_star,
                    warm_half_width_C=2.0,
                    pcore_fn=core_run.p_fn,
                    cancel_event=cancel_event,
                )
                if not ok_tp:
                    return CaneDrawResult(
                        status=SimulationStatus.INFEASIBLE,
                        S_stack_target=s_target,
                        Tmax_C=tmax_star,
                        P_core_0=p_core_0,
                        P_core_L=p_core_L,
                        message=msg_tp,
                        advice=adv_tp,
                        elapsed_s=time.perf_counter() - start,
                    )
                tmax_star = tmax_new
                proc = base_inputs.with_process(Tmax_C=tmax_star, Pcore=p_core_0)
                tension = solve_initial_tension(
                    proc,
                    materials,
                    rtol=rtol,
                    xtol=1e-12,
                    pcore_fn=core_run.p_fn,
                    cancel_event=cancel_event,
                )
                if tension.run is None or not tension.run.ok:
                    run_j = tension.run
                    return CaneDrawResult(
                        status=(
                            run_j.status
                            if run_j is not None
                            else SimulationStatus.DIVERGED
                        ),
                        S_stack_target=s_target,
                        Tmax_C=tmax_star,
                        P_core_0=p_core_0,
                        P_core_L=p_core_L,
                        message=tension.message or "Top-blocked jacket solve failed.",
                        advice="Adjust draw tension, L_cane, or Tmax window.",
                        elapsed_s=time.perf_counter() - start,
                    )
                jacket_run = tension.run
                cap_out = _solve_cane_capillaries_for_bc(
                    cap_bc,
                    jacket_run,
                    proc,
                    materials,
                    cane_cfg,
                    core_run.p_fn,
                    rtol=rtol,
                    cancel_event=cancel_event,
                )

        # ---- Stage 3: assemble SimulationResult + CaneDrawResult ----
        (
            cap_ok,
            cap_status,
            cap_runs,
            p_cap_fns,
            p_cap_0,
            p_cap_L,
            cap_msg,
            cap_adv,
            cap_ring,
        ) = cap_out

        final_pcap = (
            p_cap_0
            if len(p_cap_0) == base_inputs.nb_nested
            else (0.0,) * base_inputs.nb_nested
        )
        final_inputs = base_inputs.with_process(
            Tmax_C=tmax_star, Pcore=p_core_0, Pcap=final_pcap
        )

        # Sample axial pressure arrays onto the exact uniform grid z.
        z_stop = jacket_run.z_stop
        if cap_runs:
            for c_run in cap_runs:
                if not c_run.ok:
                    z_stop = min(z_stop, c_run.z_stop)
                    break
        z_grid = uniform_grid(z_stop, dz)
        if callable(p_core_val_or_fn):
            p_core_z = np.asarray(p_core_val_or_fn(z_grid), dtype=float)
        else:
            p_core_z = np.full_like(z_grid, float(p_core_val_or_fn), dtype=float)
        p_cap_z = tuple(
            np.asarray(fn(z_grid), dtype=float) for fn in p_cap_fns
        )

        diag_override = None
        status_override = None
        if not cap_ok:
            status_override = cap_status
            diag_override = FailureDiagnostics(
                status=cap_status,
                z_stop=z_stop,
                message=cap_msg,
                advice=cap_adv,
                ring=cap_ring,
            )

        sim = assemble_simulation_result(
            final_inputs,
            jacket_run,
            cap_runs,
            dz=dz,
            tau0=tension.tau0,
            elapsed_s=time.perf_counter() - start,
            diagnostics=diag_override,
            status_override=status_override,
            p_core_z=p_core_z,
            p_cap_z=p_cap_z,
        )

        s_stack = math.nan
        s_ie_st = math.nan
        s_ce_st: tuple[float, ...] = ()
        if len(sim.z) > 0:
            s_st_z, s_ie_z, s_ce_z = compute_cane_scaling_profiles(sim)
            s_stack = float(s_st_z[-1])
            s_ie_st = float(s_ie_z[-1])
            s_ce_st = tuple(float(arr[-1]) for arr in s_ce_z)

        if not sim.ok:
            diag = sim.diagnostics
            base_msg = diag.message if diag else "Final simulation failed."
            base_adv = (
                diag.advice
                if diag
                else "Adjust draw tension, Tmax window, or stack dimensions."
            )
            if (
                sim.status == SimulationStatus.CAPILLARY_COLLAPSE
                and cap_bc == ChannelTopBC.OPEN
            ):
                base_adv = (
                    base_adv
                    + " Increasing draw tension, lowering target S_stack, or "
                    "blocking the capillary top end reduces collapse."
                )
            return CaneDrawResult(
                status=sim.status,
                S_stack_target=s_target,
                Tmax_C=tmax_star,
                tau0=sim.tau0,
                S_stack=s_stack,
                S_ie_st=s_ie_st,
                S_ce_st=s_ce_st,
                P_core_0=p_core_0,
                P_core_L=p_core_L,
                P_cap_0=p_cap_0,
                P_cap_L=p_cap_L,
                result=sim,
                message=base_msg,
                advice=base_adv,
                elapsed_s=time.perf_counter() - start,
            )

        err = abs(s_stack - s_target) / s_target
        _notify(progress, "Cane draw finished", 1.0)
        if math.isfinite(err) and err <= 1e-4:
            return CaneDrawResult(
                status=SimulationStatus.SUCCESS,
                S_stack_target=s_target,
                Tmax_C=tmax_star,
                tau0=sim.tau0,
                S_stack=s_stack,
                S_ie_st=s_ie_st,
                S_ce_st=s_ce_st,
                P_core_0=p_core_0,
                P_core_L=p_core_L,
                P_cap_0=p_cap_0,
                P_cap_L=p_cap_L,
                result=sim,
                message=(
                    f"Converged at Tmax = {tmax_star:.2f} C "
                    f"(rel err {err:.2e})."
                ),
                advice="Inspect emergent scaling or push back to Cane & Stack.",
                elapsed_s=time.perf_counter() - start,
            )
        return CaneDrawResult(
            status=SimulationStatus.INFEASIBLE,
            S_stack_target=s_target,
            Tmax_C=tmax_star,
            tau0=sim.tau0,
            S_stack=s_stack,
            S_ie_st=s_ie_st,
            S_ce_st=s_ce_st,
            P_core_0=p_core_0,
            P_core_L=p_core_L,
            P_cap_0=p_cap_0,
            P_cap_L=p_cap_L,
            result=sim,
            message=(
                f"Solved Tmax = {tmax_star:.2f} C yielded S_stack = "
                f"{s_stack:.5g} (target {s_target:.5g}, rel err {err:.2e})."
            ),
            advice="Check Tmax bounds, draw tension, or furnace profile.",
            elapsed_s=time.perf_counter() - start,
        )
    except ComputationCancelled:
        return CaneDrawResult(
            status=SimulationStatus.CANCELLED,
            S_stack_target=s_target,
            message="Cane draw computation cancelled by the user.",
            advice="No action required.",
            elapsed_s=time.perf_counter() - start,
        )
    except Exception as exc:  # noqa: BLE001 - last-resort safety net
        return CaneDrawResult(
            status=SimulationStatus.DIVERGED,
            S_stack_target=s_target,
            message=f"Unexpected internal error: {exc!r}",
            advice="Check stack geometry and material laws.",
            elapsed_s=time.perf_counter() - start,
        )


def run_cane_sweep(
    inputs: SimulationInputs,
    cane_cfg: CaneDrawInputs,
    sweep_cfg: CaneSweepInputs,
    *,
    dz: float = DEFAULT_DZ,
    rtol: float = DEFAULT_RTOL,
    cancel_event=None,
    progress: ProgressCallback | None = None,
) -> CaneSweepResult:
    """Run a 1D ambient-pressure sweep over ``S_stack`` or ``tension``."""
    start = time.perf_counter()

    def _error_sweep(
        status: SimulationStatus, msg: str, param: str = "S_stack"
    ) -> CaneSweepResult:
        empty = np.array([], dtype=float)
        return CaneSweepResult(
            status=status,
            parameter=param,
            values=empty,
            Tmax_C=empty,
            S_stack=empty,
            S_ie_st=empty,
            S_ce_st=(),
            OD_c=empty,
            max_contact=empty,
            statuses=(),
            runs=(),
            message=msg,
            elapsed_s=time.perf_counter() - start,
        )

    try:
        if not isinstance(inputs, SimulationInputs):
            raise InputError("inputs must be a SimulationInputs instance.")
        if not isinstance(cane_cfg, CaneDrawInputs):
            raise InputError("cane_cfg must be a CaneDrawInputs instance.")
        if not isinstance(sweep_cfg, CaneSweepInputs):
            raise InputError("sweep_cfg must be a CaneSweepInputs instance.")
        sweep_cfg.validate()
        cane_cfg.validate()
        base_inputs = _ambient_cane_inputs(inputs)
        base_inputs.validate()
        MaterialSet.build(base_inputs).validate(base_inputs)
    except (InputError, ExpressionError, TypeError, ValueError) as exc:
        return _error_sweep(
            SimulationStatus.INPUT_ERROR,
            f"Invalid sweep inputs: {exc}",
            getattr(sweep_cfg, "parameter", "S_stack"),
        )

    n_pts = int(sweep_cfg.n_points)
    nb = base_inputs.nb_nested
    values = np.linspace(float(sweep_cfg.start), float(sweep_cfg.stop), n_pts)
    tmax_arr = np.full(n_pts, math.nan, dtype=float)
    s_stack_arr = np.full(n_pts, math.nan, dtype=float)
    s_ie_arr = np.full(n_pts, math.nan, dtype=float)
    s_ce_arrs = tuple(np.full(n_pts, math.nan, dtype=float) for _ in range(nb))
    odc_arr = np.full(n_pts, math.nan, dtype=float)
    contact_arr = np.full(n_pts, math.nan, dtype=float)
    statuses: list[SimulationStatus] = [SimulationStatus.CANCELLED] * n_pts
    runs: list[CaneDrawResult] = []

    warm_t: float | None = None
    cancelled = False
    for k, val in enumerate(values):
        _notify(
            progress,
            f"Sweep point {k + 1}/{n_pts}",
            float(k) / float(n_pts),
        )
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        if sweep_cfg.parameter == "S_stack":
            step_inputs = base_inputs
            step_cfg = CaneDrawInputs(
                S_stack_target=float(val),
                Tmax_min_C=cane_cfg.Tmax_min_C,
                Tmax_max_C=cane_cfg.Tmax_max_C,
                core_bc=cane_cfg.core_bc,
                cap_bc=cane_cfg.cap_bc,
                L_cane=cane_cfg.L_cane,
            )
        else:
            step_inputs = base_inputs.with_process(tension=float(val))
            step_cfg = cane_cfg
        res = run_cane_draw(
            step_inputs,
            step_cfg,
            dz=dz,
            rtol=rtol,
            warm_Tmax_C=warm_t,
            cancel_event=cancel_event,
        )
        runs.append(res)
        statuses[k] = res.status
        if res.status == SimulationStatus.CANCELLED:
            cancelled = True
            break
        if res.ok:
            warm_t = res.Tmax_C
            tmax_arr[k] = res.Tmax_C
            s_stack_arr[k] = res.S_stack
            s_ie_arr[k] = res.S_ie_st
            for i in range(min(nb, len(res.S_ce_st))):
                s_ce_arrs[i][k] = res.S_ce_st[i]
            odc_arr[k] = res.OD_c
            if res.result is not None and res.result.max_rc1_over_rcontact is not None:
                contact_arr[k] = float(res.result.max_rc1_over_rcontact)

    n_ok = sum(1 for st in statuses if st == SimulationStatus.SUCCESS)
    if cancelled:
        status = SimulationStatus.CANCELLED
        msg = f"Sweep cancelled ({n_ok}/{n_pts} points completed)."
    elif n_ok > 0:
        status = SimulationStatus.SUCCESS
        msg = f"Sweep completed: {n_ok}/{n_pts} points converged."
    else:
        status = SimulationStatus.INFEASIBLE
        msg = "No sweep point converged inside the Tmax window."
    _notify(progress, msg, 1.0)
    return CaneSweepResult(
        status=status,
        parameter=sweep_cfg.parameter,
        values=values,
        Tmax_C=tmax_arr,
        S_stack=s_stack_arr,
        S_ie_st=s_ie_arr,
        S_ce_st=s_ce_arrs,
        OD_c=odc_arr,
        max_contact=contact_arr,
        statuses=tuple(statuses),
        runs=tuple(runs),
        message=msg,
        elapsed_s=time.perf_counter() - start,
    )
