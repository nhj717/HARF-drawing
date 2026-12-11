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
from collections.abc import Sequence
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
    solve_capillary,
    solve_jacket,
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
    model = JacketModel(inputs, materials)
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
    """Solve ``Tmax`` via 1D Brent to hit ``S_stack`` at ambient pressure.

    All internal pressures are strictly hard-locked to ``0 Pa``
    (``Pcore = 0.0`` and ``Pcap = (0.0, ...)``).  Returns structured
    diagnostics on invalid inputs, infeasibility, collapse, or
    cancellation without raising unhandled exceptions.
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
            return ((s_val - s_target) / s_target, s_val, SimulationStatus.SUCCESS)
        xi = 1.0 + (L - run.z_stop) / L if L > 0.0 else 2.0
        if run.ok:
            tau_L = float(run.y_end[0])
            if tau_L < base_inputs.tension:
                return (+10.0 * xi, None, SimulationStatus.VELOCITY_BLOWUP)
            return (-10.0 * xi, None, SimulationStatus.TENSION_LOSS)
        if run.status in _TENSION_NEGATIVE:
            return (-10.0 * xi, None, run.status)
        return (+10.0 * xi, None, run.status)

    try:
        bracket: tuple[float, float] | None = None
        if (
            warm_Tmax_C is not None
            and math.isfinite(warm_Tmax_C)
            and t_min < warm_Tmax_C < t_max
        ):
            w_lo = max(t_min, float(warm_Tmax_C) - 35.0)
            w_hi = min(t_max, float(warm_Tmax_C) + 35.0)
            if w_hi > w_lo:
                f_lo, _, _ = eval_point(w_lo, 1e-7, 1e-9)
                f_hi, _, _ = eval_point(w_hi, 1e-7, 1e-9)
                if f_lo <= 0.0 <= f_hi:
                    bracket = (w_lo, w_hi)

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
                bracket = _select_cane_bracket(
                    t_grid[: len(evals)], evals
                )
                if bracket is not None:
                    break
            if bracket is None:
                msg, adv = _infeasible_cane_advice(
                    s_target, t_min, t_max, evals
                )
                return CaneDrawResult(
                    status=SimulationStatus.INFEASIBLE,
                    S_stack_target=s_target,
                    message=msg,
                    advice=adv,
                    elapsed_s=time.perf_counter() - start,
                )

        _notify(progress, "Refining Tmax (Brent)", 0.45)

        def f_brent(t_val: float) -> float:
            val, _, _ = eval_point(t_val, 1e-7, 1e-9)
            return val

        tmax_star = float(
            brentq(f_brent, bracket[0], bracket[1], xtol=1e-4, maxiter=60)
        )

        _notify(progress, "Integrating final cane trajectory", 0.75)
        final_inputs = base_inputs.with_process(Tmax_C=tmax_star)
        sim = run_direct_simulation(
            final_inputs, dz=dz, rtol=rtol, cancel_event=cancel_event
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
            if sim.status == SimulationStatus.CAPILLARY_COLLAPSE:
                base_adv = (
                    base_adv
                    + " Increasing draw tension or lowering target S_stack "
                    "reduces capillary collapse at ambient pressure."
                )
            return CaneDrawResult(
                status=sim.status,
                S_stack_target=s_target,
                Tmax_C=tmax_star,
                tau0=sim.tau0,
                S_stack=s_stack,
                S_ie_st=s_ie_st,
                S_ce_st=s_ce_st,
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
