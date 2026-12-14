"""Piecewise jacket & capillary ODE integrators with a crash-proof net.

The axial domain ``z in [0, L]`` is split at ``L_four``:

* hot zone ``[0, L_four]``: ambient ``Ta = Tmax * profil(z) + 273.15 K``
  (``Tmax`` is the furnace set point in degrees Celsius, used as the
  profile amplitude in kelvin, exactly like the MATLAB app);
* cold zone ``(L_four, L]``: ambient ``Ta = Text + 273.15 K``.

The jacket is integrated with the mass-conservation reduction
``y_J = [tau, w, u_J, T]`` where ``u_J = R^2 w`` and the bore flux
follows from the invariant ``r^2 w = u_J - Delta_J0`` with
``Delta_J0 = (R0^2 - r0^2) w0``.  Each nested capillary ring is then
integrated as a decoupled 1-state ODE ``u_{c,i} = R_{c,i}^2 w`` driven
along the cached dense jacket trajectory ``(w(z), T(z))``, using
``r_{c,i}^2 w = u_{c,i} - Delta_{c0,i}``.

Every RHS is guarded (floored radii, clamped material laws) and wrapped
in a last-resort ``except`` returning huge derivatives so the
integrator rejects the step; terminal events catch breakdowns (bore
collapse, blow-up, tension loss, velocity loss/blow-up) before any
singularity is reached.  ``DOP853`` is used with a ``Radau`` fallback
on step collapse (``solve_ivp`` status ``-1``) or excessive stiffness
(``nfev > 100_000``).

:func:`rhs_unreduced` provides the unreduced ``(5 + 2*N_nested)``
transcription of ``RK_perso.m`` / ``RK_perso7/9/11.m`` (with the
``273.15`` K offset fix and the ``viscosity_3`` ring-3 bug fix) for
parity testing against the reduced solver.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.special import polygamma

from src.materials import MaterialSet
from src.models import (
    DEFAULT_P_ATM_PA,
    DEFAULT_T_ROOM_K,
    SimulationInputs,
    SimulationStatus,
)

__all__ = [
    "CAPILLARY_ATOL",
    "DEFAULT_DZ",
    "DEFAULT_RTOL",
    "JACKET_ATOL",
    "CapillaryModel",
    "CapillaryRun",
    "ComputationCancelled",
    "DenseTrajectory",
    "JacketModel",
    "JacketRun",
    "TopBlockedCapillariesRun",
    "TopBlockedCoreRun",
    "assemble_simulation_result",
    "core_channel_conductance_factor",
    "hanging_cane_exit_gauge_pressure",
    "rhs_unreduced",
    "solve_capillaries_top_blocked",
    "solve_capillary",
    "solve_core_top_blocked",
    "solve_jacket",
    "sutherland_air_viscosity",
    "tangent_annulus_conductance_factor",
    "uniform_grid",
    "unreduced_atol",
]

#: Uniform axial resampling step [m].
DEFAULT_DZ = 1e-5
#: Default relative tolerance of the ODE integrators.
DEFAULT_RTOL = 1e-9
#: Absolute tolerances per jacket state [tau, w, u_J, T].
JACKET_ATOL = (1e-12, 1e-15, 1e-20, 1e-9)
#: Absolute tolerance of the 1-state capillary integrator.
CAPILLARY_ATOL = 1e-22
#: DOP853 evaluation budget before the Radau fallback kicks in.
_MAX_NFEV_FALLBACK = 100_000
#: Last-resort derivative magnitude returned by guarded RHS calls.
_HUGE = 1e30
#: Relative bore-flux collapse threshold: the terminal collapse event
#: fires once the bore mass flux ``r^2 w`` drops below this fraction of
#: its initial value ``r0^2 w0``.  Viscous bore collapse decays
#: asymptotically (it never reaches an absolute floor), so only a
#: relative threshold catches strong suction (Pcore ~ -2e4 Pa, where
#: the flux falls below 3% of its initial value) while legitimate
#: thin-bore draws stay above ~14%.
_BORE_COLLAPSE_REL = 0.1

_JACKET_EVENT_STATUSES = (
    (SimulationStatus.JACKET_COLLAPSE, "jacket_collapse"),
    (SimulationStatus.JACKET_BLOWUP, "jacket_blowup"),
    (SimulationStatus.TENSION_LOSS, "tension_loss"),
    (SimulationStatus.VELOCITY_BLOWUP, "velocity_blowup"),
    (SimulationStatus.VELOCITY_COLLAPSE, "velocity_collapse"),
)

_CAPILLARY_EVENT_STATUSES = (
    (SimulationStatus.CAPILLARY_COLLAPSE, "capillary_collapse"),
    (SimulationStatus.CAPILLARY_BLOWUP, "capillary_blowup"),
)


class ComputationCancelled(RuntimeError):
    """Raised cooperatively when the user cancels a running computation."""


# --------------------------------------------------------------------------
# Dense piecewise trajectory
# --------------------------------------------------------------------------


class DenseTrajectory:
    """Piecewise dense ODE solution, callable on ``z in [0, z_end]``.

    Built from an ordered sequence of ``(t_end, scipy_sol)`` pieces
    covering ``[0, t_end_1], [t_end_1, t_end_2], ...``.  Calling with a
    scalar returns the state vector ``(n,)``; calling with an array
    returns ``(n, m)`` (mode-major, one column per grid point).
    """

    def __init__(
        self, pieces: Sequence[tuple], n_state: int
    ) -> None:
        if not pieces:
            raise ValueError("at least one solution piece is required")
        self._bounds = [float(p[0]) for p in pieces]
        self._sols = [p[1] for p in pieces]
        self.z_end = self._bounds[-1]
        self.n_state = int(n_state)

    def __call__(self, z):
        z_arr = np.atleast_1d(np.asarray(z, dtype=float))
        zc = np.clip(z_arr, 0.0, self.z_end)
        idx = np.searchsorted(self._bounds, zc, side="left")
        idx = np.clip(idx, 0, len(self._sols) - 1)
        out = np.empty((self.n_state, zc.size), dtype=float)
        for k, sol in enumerate(self._sols):
            mask = idx == k
            if mask.any():
                out[:, mask] = sol.sol(zc[mask])
        if np.ndim(z) == 0:
            return out[:, 0]
        return out

    def state(self, z):
        """State vector at scalar ``z`` (clipped into ``[0, z_end]``)."""
        return self.__call__(float(z))

    def w(self, z) -> float:
        """Cached jacket speed ``w(z)`` [m/s]."""
        return float(self.state(z)[1])

    def T(self, z) -> float:
        """Cached jacket temperature ``T(z)`` [K]."""
        return float(self.state(z)[3])


# --------------------------------------------------------------------------
# Jacket model (reduced 4-state)
# --------------------------------------------------------------------------


def _annulus_flux_rhs(
    delta_p: float,
    r_out_sq: float,
    r_in_sq: float,
    mu: float,
    gamma: float,
) -> float:
    """Area-flux derivative ``d(R^2 w)/dz`` of one viscous annulus."""
    r_out = math.sqrt(r_out_sq)
    r_in = math.sqrt(r_in_sq)
    r_out_sq = r_out * r_out
    r_in_sq = r_in * r_in
    return (
        delta_p * r_in_sq * r_out_sq - gamma * r_in * r_out * (r_in + r_out)
    ) / (mu * (r_out_sq - r_in_sq))


def _jacket_derivatives(
    model: JacketModel,
    z: float,
    tau: float,
    w: float,
    R2: float,
    r2: float,
    T: float,
) -> tuple[float, float, float, float]:
    """Shared jacket ODE RHS ``(dtaudz, dwdz, duJdz, dTdz)``."""
    R = math.sqrt(R2)
    r = math.sqrt(r2)
    R2 = R * R
    r2 = r * r
    mu = model.m.viscosity(T)
    gam = model.m.gamma(T)
    rho = model.m.rho(T)
    cp = model.m.cp(T)
    area = R2 - r2
    dwdz = tau / (3.0 * math.pi * mu * area)
    pcore = (
        model.Pcore
        if model.pcore_fn is None
        else float(model.pcore_fn(z))
    )
    duJdz = _annulus_flux_rhs(pcore, R2, r2, mu, gam)
    dtaudz = (
        rho * math.pi * area * (w * dwdz - model.g)
        - gam * math.pi * (duJdz - R2 * dwdz) / (2.0 * R * w)
        - gam * math.pi * (duJdz - r2 * dwdz) / (2.0 * r * w)
    )
    Ta = model.ambient(z)
    dTdz = (
        R * model.N_heat * (Ta - T)
        + R
        * model.sigma
        * (model.m.alpha(Ta) * Ta**4 - model.m.alpha(T) * T**4)
    ) * 2.0 / (area * rho * cp * w)
    return (dtaudz, dwdz, duJdz, dTdz)


class JacketModel:
    """Reduced 4-state jacket ODE model ``y = [tau, w, u_J, T]``.

    Mirrors ``RK_perso.m`` with ``r^2 w = u_J - Delta_J0`` and the
    fixed ``273.15`` K offsets (``Ta = Tmax*profil(z) + 273.15`` in the
    hot zone, ``Ta = Text + 273.15`` in the cold zone).
    """

    def __init__(
        self,
        inputs: SimulationInputs,
        materials: MaterialSet,
        pcore_fn: Callable[[float], float] | None = None,
    ) -> None:
        self.inputs = inputs
        self.m = materials
        self.R0 = inputs.R0
        self.r0 = inputs.r0
        self.w0 = inputs.w0
        self.dJ0 = inputs.delta_J0
        self.Pcore = inputs.Pcore
        self.pcore_fn = pcore_fn
        self.g = inputs.g
        self.sigma = inputs.sigma
        self.N_heat = inputs.N_heat
        self.L = inputs.L
        self.Lfour = inputs.Lfour
        self.T_amp = inputs.Tmax_C
        self.Text_K = inputs.Text_C + 273.15
        self.T0 = (
            inputs.Tmax_C * materials.profil.scalar(0.0)
            + 273.15
            - inputs.dT0
        )
        # Guards only ever matter inside rejected trial steps: the
        # terminal events fire long before these floors are reached.
        self._w_floor = 1e-12 * inputs.w0
        self._R2_floor = 1e-16 * inputs.R0**2
        self._r2_floor = 1e-16 * inputs.r0**2

    # -- ambient ---------------------------------------------------------
    def ambient(self, z: float) -> float:
        """Ambient temperature ``Ta(z)`` [K] (piecewise hot/cold)."""
        if z <= self.Lfour:
            return self.T_amp * self.m.profil.scalar(z) + 273.15
        return self.Text_K

    def ambient_array(self, z: np.ndarray) -> np.ndarray:
        """Vectorized ambient temperature along ``z`` [K]."""
        z = np.asarray(z, dtype=float)
        Ta = np.full(z.shape, self.Text_K)
        hot = z <= self.Lfour
        if hot.any():
            Ta[hot] = self.T_amp * self.m.profil.vector(z[hot]) + 273.15
        return Ta

    # -- right-hand side ---------------------------------------------------
    def rhs(self, z: float, y):
        """Guarded RHS of the reduced jacket ODE (never raises)."""
        try:
            tau = float(y[0])
            w_raw = float(y[1])
            uJ = float(y[2])
            T = float(y[3])
            if not (
                math.isfinite(tau)
                and math.isfinite(w_raw)
                and math.isfinite(uJ)
                and math.isfinite(T)
            ):
                return (_HUGE, _HUGE, _HUGE, _HUGE)
            w = max(w_raw, self._w_floor)
            R2 = max(uJ / w, self._R2_floor)
            r2 = max((uJ - self.dJ0) / w, self._r2_floor)
            out = _jacket_derivatives(self, z, tau, w, R2, r2, T)
            if not all(math.isfinite(v) and abs(v) <= _HUGE for v in out):
                return (_HUGE, _HUGE, _HUGE, _HUGE)
            return out
        except (ArithmeticError, ValueError):
            return (_HUGE, _HUGE, _HUGE, _HUGE)

    # -- terminal events ---------------------------------------------------
    def events(self) -> list:
        """Terminal breakdown events (all ``direction=-1``)."""
        dJ0 = self.dJ0
        R0sq = self.R0**2
        w0 = self.w0
        # Viscous bore collapse decays asymptotically, so the event
        # floor is the larger of the ultra-tight absolute floor and a
        # relative floor on the initial bore flux ``r0^2 w0``.
        bore_floor = max(
            1e-12 * dJ0, _BORE_COLLAPSE_REL * self.r0**2 * w0
        )

        def collapse(z, y):
            return (y[2] - dJ0) - bore_floor

        def blowup(z, y):
            return 100.0 * R0sq * y[1] - y[2]

        def tension(z, y):
            return y[0] - 1e-9

        def vel_blowup(z, y):
            return 1e5 * w0 - y[1]

        def vel_collapse(z, y):
            return y[1] - 1e-3 * w0

        events = [collapse, blowup, tension, vel_blowup, vel_collapse]
        for ev in events:
            ev.terminal = True
            ev.direction = -1.0
        return events


# --------------------------------------------------------------------------
# Capillary model (decoupled 1-state per ring)
# --------------------------------------------------------------------------


class CapillaryModel:
    """Decoupled 1-state capillary ODE ``u_c = R_c^2 w`` of one ring.

    Driven along the cached dense jacket trajectory ``(w(z), T(z))``
    by the ring pressure difference ``DeltaP_i``; the bore flux obeys
    ``r_c^2 w = u_c - Delta_c0`` with ``Delta_c0 = (Rc0^2-rc0^2) w0``.
    """

    def __init__(
        self,
        inputs: SimulationInputs,
        materials: MaterialSet,
        ring_index: int,
        delta_p: float,
        jacket_traj: DenseTrajectory,
        jacket_z_end: float,
        dp_fn: Callable[[float], float] | None = None,
    ) -> None:
        ring = inputs.rings[ring_index]
        self.ring_index = int(ring_index)
        self.Rc0 = ring.Rc0
        self.rc0 = ring.rc0
        self.w0 = inputs.w0
        self.Lfour = inputs.Lfour
        self.dc0 = inputs.delta_c0(ring_index)
        self.dP = float(delta_p)
        self.dp_fn = dp_fn
        self.mats = materials.rings[ring_index]
        self.traj = jacket_traj
        self.z_max = float(jacket_z_end)
        self._w_floor = 1e-12 * inputs.w0
        self._Rc2_floor = 1e-16 * ring.Rc0**2
        self._rc2_floor = 1e-16 * ring.rc0**2

    def rhs(self, z: float, y):
        """Guarded RHS of the 1-state capillary ODE (never raises)."""
        try:
            yj = self.traj.state(min(float(z), self.z_max))
            w_raw = float(yj[1])
            T = float(yj[3])
            uc = float(y[0])
            if not (
                math.isfinite(w_raw)
                and math.isfinite(T)
                and math.isfinite(uc)
            ):
                return (_HUGE,)
            w = max(w_raw, self._w_floor)
            Rc2 = max(uc / w, self._Rc2_floor)
            rc2 = max((uc - self.dc0) / w, self._rc2_floor)
            mu = self.mats.viscosity(T)
            gam = self.mats.gamma(T)
            dp = self.dP if self.dp_fn is None else float(self.dp_fn(float(z)))
            val = _annulus_flux_rhs(dp, Rc2, rc2, mu, gam)
            if not (math.isfinite(val) and abs(val) <= _HUGE):
                return (_HUGE,)
            return (val,)
        except (ArithmeticError, ValueError):
            return (_HUGE,)

    def events(self) -> list:
        """Terminal capillary breakdown events (all ``direction=-1``)."""
        dc0 = self.dc0
        Rc0sq = self.Rc0**2
        traj = self.traj
        w_floor = self._w_floor

        def collapse(z, y):
            return (y[0] - dc0) - 1e-12 * dc0

        def blowup(z, y):
            w = float(traj.state(min(float(z), traj.z_end))[1])
            w = max(w, w_floor)
            return 100.0 * Rc0sq * w - y[0]

        events = [collapse, blowup]
        for ev in events:
            ev.terminal = True
            ev.direction = -1.0
        return events


# --------------------------------------------------------------------------
# Integration drivers
# --------------------------------------------------------------------------


def _checked_rhs(
    rhs: Callable, cancel_event
) -> Callable:
    """Wrap an RHS with a cooperative-cancellation check."""
    if cancel_event is None:
        return rhs

    def wrapped(z, y):
        if cancel_event.is_set():
            raise ComputationCancelled()
        return rhs(z, y)

    return wrapped


def _triggered_event(sol) -> int | None:
    """Index of the terminal event that stopped ``sol`` (or None)."""
    for i, t_events in enumerate(sol.t_events):
        if t_events is not None and len(t_events) > 0:
            return i
    return None


def _integrate_segment(
    rhs,
    events,
    t0: float,
    t1: float,
    y0: np.ndarray,
    rtol: float,
    atol,
    cancel_event,
):
    """Integrate one segment with DOP853 and a Radau fallback.

    Returns ``(sol, used_radau)``.  The fallback triggers when DOP853
    fails (``status == -1``) or exhausts the evaluation budget.
    """
    if t1 <= t0:
        raise ValueError(f"empty segment [{t0}, {t1}]")
    sol = solve_ivp(
        rhs,
        (t0, t1),
        y0,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        dense_output=True,
        events=events,
    )
    if sol.status == 1:
        return sol, False  # a terminal event is a definitive answer
    needs_fallback = sol.status == -1 or sol.nfev > _MAX_NFEV_FALLBACK
    if not needs_fallback:
        return sol, False
    sol2 = solve_ivp(
        rhs,
        (t0, t1),
        y0,
        method="Radau",
        rtol=rtol,
        atol=atol,
        dense_output=True,
        events=events,
    )
    radau_ok = sol2.status in (0, 1)
    if radau_ok and (sol.status == -1 or sol2.t[-1] >= sol.t[-1]):
        return sol2, True
    return sol, False


@dataclass
class JacketRun:
    """Outcome of one jacket integration."""

    ok: bool
    status: SimulationStatus
    event_name: str | None
    z_stop: float
    traj: DenseTrajectory
    y_end: np.ndarray
    nfev: int
    used_radau: bool
    message: str = ""
    model: JacketModel | None = field(default=None, repr=False)


@dataclass
class CapillaryRun:
    """Outcome of one capillary-ring integration."""

    ok: bool
    status: SimulationStatus
    event_name: str | None
    z_stop: float
    traj: DenseTrajectory
    uc_end: float
    nfev: int
    used_radau: bool
    ring: int
    message: str = ""


def _integrate_piecewise(
    rhs,
    events,
    z_end: float,
    l_four: float,
    y0: np.ndarray,
    rtol: float,
    atol,
    cancel_event,
    event_statuses: Sequence[tuple[SimulationStatus, str]],
):
    """Integrate ``[0, z_end]`` split at ``l_four`` if inside ``(0, z_end)``."""
    nfev = 0
    used_radau = False
    pieces: list[tuple[float, object]] = []
    if 0.0 < l_four < z_end:
        bounds = ((0.0, l_four), (l_four, z_end))
    else:
        bounds = ((0.0, z_end),)
    y_curr = y0
    last = None
    ev = None
    for t0, t1 in bounds:
        sol, fallback = _integrate_segment(
            rhs, events, t0, t1, y_curr, rtol, atol, cancel_event
        )
        nfev += int(sol.nfev)
        used_radau |= fallback
        pieces.append((float(sol.t[-1]), sol))
        last = sol
        ev = _triggered_event(sol)
        if ev is not None or sol.status != 0:
            break
        y_curr = sol.y[:, -1]
    assert last is not None
    if ev is not None:
        status, event_name = event_statuses[ev]
    elif last.status == -1:
        status, event_name = SimulationStatus.DIVERGED, None
    else:
        status, event_name = SimulationStatus.SUCCESS, None
    ok = ev is None and last.status == 0
    return (
        ok,
        status,
        event_name,
        float(last.t[-1]),
        DenseTrajectory(pieces, n_state=y0.size),
        np.asarray(last.y[:, -1], dtype=float),
        nfev,
        used_radau,
        "" if last.status != -1 else last.message,
    )


def solve_jacket(
    model: JacketModel,
    tau0: float,
    *,
    rtol: float = DEFAULT_RTOL,
    atol=JACKET_ATOL,
    cancel_event=None,
) -> JacketRun:
    """Integrate the jacket ODE from ``z=0`` with initial tension ``tau0``.

    Hot and cold zones are integrated as chained segments (matching the
    two ``ode45`` calls of the MATLAB reference).  The returned
    trajectory covers ``[0, z_stop]`` where ``z_stop < L`` on breakdown.
    """
    y0 = np.array(
        [tau0, model.w0, model.R0**2 * model.w0, model.T0], dtype=float
    )
    ok, status, event_name, z_stop, traj, y_end, nfev, used_radau, msg = (
        _integrate_piecewise(
            _checked_rhs(model.rhs, cancel_event),
            model.events(),
            model.L,
            model.Lfour,
            y0,
            rtol,
            atol,
            cancel_event,
            _JACKET_EVENT_STATUSES,
        )
    )
    return JacketRun(
        ok=ok,
        status=status,
        event_name=event_name,
        z_stop=z_stop,
        traj=traj,
        y_end=y_end,
        nfev=nfev,
        used_radau=used_radau,
        message=msg,
        model=model,
    )


def solve_capillary(
    model: CapillaryModel,
    *,
    rtol: float = DEFAULT_RTOL,
    atol=CAPILLARY_ATOL,
    cancel_event=None,
) -> CapillaryRun:
    """Integrate one capillary ring along the cached jacket trajectory."""
    if model.z_max <= 0.0:
        uc0 = model.Rc0**2 * model.w0
        return CapillaryRun(
            ok=True,
            status=SimulationStatus.SUCCESS,
            event_name=None,
            z_stop=0.0,
            traj=DenseTrajectory([(0.0, _ConstantSolution([uc0]))], 1),
            uc_end=uc0,
            nfev=0,
            used_radau=False,
            ring=model.ring_index,
        )
    y0 = np.array([model.Rc0**2 * model.w0], dtype=float)
    ok, status, event_name, z_stop, traj, y_end, nfev, used_radau, msg = (
        _integrate_piecewise(
            _checked_rhs(model.rhs, cancel_event),
            model.events(),
            model.z_max,
            model.Lfour,
            y0,
            rtol,
            atol,
            cancel_event,
            _CAPILLARY_EVENT_STATUSES,
        )
    )
    return CapillaryRun(
        ok=ok,
        status=status,
        event_name=event_name,
        z_stop=z_stop,
        traj=traj,
        uc_end=float(y_end[0]),
        nfev=nfev,
        used_radau=used_radau,
        ring=model.ring_index,
        message=msg,
    )


class _ConstantSolution:
    """Trivial dense solution holding a constant ``n``-state vector."""

    def __init__(self, y0) -> None:
        self._y0 = np.atleast_1d(np.asarray(y0, dtype=float))

    def sol(self, z):
        z_arr = np.atleast_1d(np.asarray(z, dtype=float))
        return np.repeat(self._y0[:, None], z_arr.size, axis=1)


# --------------------------------------------------------------------------
# Uniform resampling & result assembly
# --------------------------------------------------------------------------


def uniform_grid(z_stop: float, dz: float = DEFAULT_DZ) -> np.ndarray:
    """Uniform grid on ``[0, z_stop]`` with spacing ``<= dz`` (>= 2 pts)."""
    z_stop = float(z_stop)
    if not math.isfinite(z_stop) or z_stop <= 0.0:
        return np.zeros(1)
    n = max(math.ceil(z_stop / dz - 1e-9), 1)
    return np.linspace(0.0, z_stop, n + 1)


def assemble_simulation_result(
    inputs: SimulationInputs,
    jacket_run: JacketRun,
    capillary_runs: Sequence[CapillaryRun],
    *,
    dz: float = DEFAULT_DZ,
    tau0: float = 0.0,
    elapsed_s: float = 0.0,
    diagnostics=None,
    status_override: SimulationStatus | None = None,
    p_core_z: np.ndarray | None = None,
    p_cap_z: Sequence[np.ndarray] = (),
):
    """Build a :class:`SimulationResult` from a jacket + capillary runs.

    On capillary failure the partial trajectories are truncated at the
    earliest breakdown position so every array covers the same
    ``[0, z_stop]`` span.  ``status_override`` forces the reported
    status (e.g. :attr:`SimulationStatus.NO_DRAW`) when the ODEs
    integrated cleanly but the outcome is still not a valid draw.
    """
    from src.models import FailureDiagnostics, SimulationResult

    status = SimulationStatus.SUCCESS
    z_stop = jacket_run.z_stop
    ring = None
    event_name = jacket_run.event_name
    if not jacket_run.ok:
        status = jacket_run.status
    else:
        for i, cap in enumerate(capillary_runs):
            if not cap.ok:
                status = cap.status
                z_stop = min(z_stop, cap.z_stop)
                ring = i + 1
                event_name = cap.event_name
                break
    if status_override is not None:
        status = status_override

    z = uniform_grid(z_stop, dz)
    y = jacket_run.traj(z)
    tau, w, uJ, T = y[0], y[1], y[2], y[3]
    dJ0 = inputs.delta_J0
    R = np.sqrt(np.maximum(uJ / w, 0.0))
    r = np.sqrt(np.maximum((uJ - dJ0) / w, 0.0))
    Ta = (
        jacket_run.model.ambient_array(z)
        if jacket_run.model is not None
        else np.full_like(z, inputs.Text_C + 273.15)
    )
    Rc_list = []
    rc_list = []
    for i, cap in enumerate(capillary_runs):
        uc = cap.traj(z)[0]
        dc0 = inputs.delta_c0(i)
        Rc_list.append(np.sqrt(np.maximum(uc / w, 0.0)))
        rc_list.append(np.sqrt(np.maximum((uc - dc0) / w, 0.0)))
    if diagnostics is None:
        if status == SimulationStatus.SUCCESS:
            diagnostics = None
        else:
            diagnostics = FailureDiagnostics.from_status(
                status, z_stop, ring=ring, event_name=event_name
            )
    return SimulationResult(
        status=status,
        inputs=inputs,
        z=z,
        tau=tau,
        w=w,
        T=T,
        Ta=Ta,
        R=R,
        r=r,
        Rc=tuple(Rc_list),
        rc=tuple(rc_list),
        tau0=tau0,
        diagnostics=diagnostics,
        elapsed_s=elapsed_s,
        P_core_z=None if p_core_z is None else np.asarray(p_core_z, dtype=float),
        P_cap_z=tuple(np.asarray(a, dtype=float) for a in p_cap_z),
    )


# --------------------------------------------------------------------------
# Top-blocked & nested-channel gas-flow physics (Stage-1 cane drawing)
# --------------------------------------------------------------------------


def sutherland_air_viscosity(T: float | np.ndarray) -> float | np.ndarray:
    """Dynamic viscosity of air ``mu_g(T)`` [Pa s] via Sutherland's law.

    Temperature ``T`` [K] is safely clamped to ``[200, 5000] K``.
    """
    tc = np.clip(np.asarray(T, dtype=float), 200.0, 5000.0)
    val = 1.716e-5 * (tc / 273.15) ** 1.5 * (273.15 + 110.4) / (tc + 110.4)
    return float(val) if np.ndim(T) == 0 else val


def tangent_annulus_conductance_factor(
    kappa: float | np.ndarray,
) -> float | np.ndarray:
    """Exact laminar Poiseuille conductance factor for a tangent eccentric annulus.

    For an inner cylinder of outer radius ``R_in`` sitting tangent inside a
    bore of radius ``r_out`` with radius ratio ``kappa = R_in / r_out`` in
    ``[0, 1)``, returns ``phi_tangent(kappa)`` such that the Poiseuille flux is
    ``Q = (pi r_out^4 / (8 mu_g)) * phi_tangent(kappa) * (-dp/dz)``:

    .. math::
        \\phi_{\\text{tangent}}(\\kappa)
        = 1 - \\kappa^4 - 4 \\kappa^2 \\psi_1\\!\\left(\\frac{1}{1 - \\kappa}\\right)

    Uses the exact narrow-gap expansion
    ``(10/3) d^3 - 5 d^4 + 2 d^5`` (``d = 1 - kappa``) for ``kappa >= 0.999``,
    exact ``1.0`` for ``kappa <= 0``, and ``0.0`` for ``kappa >= 1``.
    """
    k_in = np.asarray(kappa, dtype=float)
    scalar = k_in.ndim == 0
    k = np.atleast_1d(k_in)
    out = np.ones_like(k, dtype=float)
    mid = (k > 0.0) & (k < 0.999)
    if np.any(mid):
        km = k[mid]
        out[mid] = 1.0 - km**4 - 4.0 * km**2 * polygamma(1, 1.0 / (1.0 - km))
    hi = k >= 0.999
    if np.any(hi):
        d = np.clip(1.0 - k[hi], 0.0, 1.0)
        out[hi] = (10.0 / 3.0) * d**3 - 5.0 * d**4 + 2.0 * d**5
    out = np.maximum(out, 0.0)
    return float(out[0]) if scalar else out


def core_channel_conductance_factor(
    r: float | np.ndarray,
    Rc1: float | np.ndarray,
    n_cap: int,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Free gas area ``A_free`` [m^2] and effective ``r_eff^4`` [m^4] of the core.

    For a circular bore of radius ``r`` lined with ``n_cap`` tangent
    capillaries of outer radius ``Rc1``:

    * ``A_free = pi * max(r^2 - n_cap * Rc1^2, 0.01 * r^2)``
    * ``r_inscr = max(r - 2 * Rc1, 0)`` (inscribed central core circle)
    * ``r_h = (A_free / pi) / (r + n_cap * Rc1)`` (wetted hydraulic radius)
    * ``r_eff^4 = max(r_inscr^4, (A_free / pi) * r_h^2)``

    Reduces identically to ``(pi * r^2, r^4)`` as ``Rc1 -> 0``, remains
    strictly positive even when ``n_cap = 2`` touches at the center, and obeys
    Rayleigh's Stokes monotonicity lower bound ``>= r_inscr^4``.
    """
    scalar = np.ndim(r) == 0 and np.ndim(Rc1) == 0
    r_arr = np.maximum(np.asarray(r, dtype=float), 1e-15)
    rc1_arr = np.maximum(np.asarray(Rc1, dtype=float), 0.0)
    n = max(int(n_cap), 0)
    free_r2 = np.maximum(r_arr**2 - n * rc1_arr**2, 0.01 * r_arr**2)
    A_free = math.pi * free_r2
    r_inscr = np.maximum(r_arr - 2.0 * rc1_arr, 0.0)
    r_h = free_r2 / np.maximum(r_arr + n * rc1_arr, 1e-15)
    r_eff4 = np.maximum(r_inscr**4, free_r2 * r_h**2)
    if scalar:
        return float(A_free), float(r_eff4)
    return A_free, r_eff4


def hanging_cane_exit_gauge_pressure(
    Phi: float,
    inv_c_L: float,
    A_L: float,
    w_L: float,
    L_cane: float,
    *,
    p_atm: float = DEFAULT_P_ATM_PA,
) -> float:
    """Exact compressible isothermal gauge pressure ``p(L)`` [Pa] at furnace exit.

    Integrates the steady moving-wall compressible Poiseuille equation backward
    from the open bottom tip ``z = L + L_cane`` (``P = p_atm``) to ``z = L``,
    where ``inv_c_L = 8 * mu_g(T_room) / (pi * r_eff^4)`` is the hydraulic
    resistance per unit length [Pa s / m^4].  Backward integration is
    exponentially stable toward ``beta = Phi * p_atm / (A_L * w_L)`` for any
    stiffness, returns ``0.0`` identically when ``L_cane <= 0`` or
    ``inv_c_L <= 0`` (inviscid limit), and approaches the sealed equilibrium
    continuously as ``L_cane -> inf``.
    """
    if L_cane <= 0.0 or inv_c_L <= 0.0:
        return 0.0
    Aw = A_L * w_L
    if Aw <= 1e-30:
        # Stationary compressible Poiseuille limit
        p_sq = p_atm * p_atm + 2.0 * p_atm * max(Phi, 0.0) * L_cane * inv_c_L
        return math.sqrt(max(p_sq, 1.0)) - p_atm
    beta = max(Phi * p_atm / Aw, 1.0)
    lam = Aw * inv_c_L
    if lam * L_cane / max(beta, p_atm) > 40.0:
        return beta - p_atm
    n_sub = 25
    h = L_cane / n_sub
    P = p_atm
    h_lam = h * lam
    four_h_lam_beta = 4.0 * h_lam * beta
    for _ in range(n_sub):
        b = h_lam - P
        P = 0.5 * (-b + math.sqrt(b * b + four_h_lam_beta))
    return P - p_atm


@dataclass
class TopBlockedCoreRun:
    """Outcome of the 1-channel top-blocked central-core gas BVP."""

    ok: bool
    p_fn: Callable[[float | np.ndarray], float | np.ndarray]
    P_core_0: float
    P_core_L: float
    message: str = ""


@dataclass
class TopBlockedCapillariesRun:
    """Outcome of the coupled ``2N``-state top-blocked capillary BVP."""

    ok: bool
    status: SimulationStatus
    capillary_runs: tuple[CapillaryRun, ...]
    p_cap_fns: tuple[Callable[[np.ndarray], np.ndarray], ...]
    P_cap_0: tuple[float, ...]
    P_cap_L: tuple[float, ...]
    message: str = ""
    ring: int | None = None


class _BvpRingFluxSolution:
    """Adapter exposing one ring's ``u_{c,i}(z)`` from a ``solve_bvp`` spline."""

    def __init__(self, bvp_sol, ring_idx: int, rc0_sq_w0: float, dc0: float) -> None:
        self._sol = bvp_sol
        self._state_idx = 2 * ring_idx
        self._rc0_sq_w0 = float(rc0_sq_w0)
        self._dc0 = float(dc0)

    def sol(self, z):
        z_arr = np.atleast_1d(np.asarray(z, dtype=float))
        s_val = np.maximum(self._sol.sol(z_arr)[self._state_idx], 0.0)
        uc = s_val * self._rc0_sq_w0 + self._dc0
        return uc[None, :]


def _make_bvp_mesh(
    L: float, Lfour: float, n_hot: int = 60, n_cold: int = 40
) -> np.ndarray:
    """Initial collocation mesh on ``[0, L]`` explicitly containing ``Lfour``."""
    if 0.0 < Lfour < L:
        return np.unique(
            np.concatenate(
                [np.linspace(0.0, Lfour, n_hot), np.linspace(Lfour, L, n_cold)]
            )
        )
    return np.linspace(0.0, L, n_hot + n_cold)


def solve_core_top_blocked(
    jacket_run: JacketRun,
    inputs: SimulationInputs,
    Rc1_fn: Callable[[np.ndarray], np.ndarray],
    L_cane: float,
    *,
    p_scale: float = 500.0,
    p_atm: float = DEFAULT_P_ATM_PA,
    T_room: float = DEFAULT_T_ROOM_K,
    mu_gas_scale: float = 1.0,
    cancel_event=None,
) -> TopBlockedCoreRun:
    """Solve the 1-state + 1-param compressible BVP for top-blocked core pressure.

    State: ``q(z) = p_core(z) / p_scale``; parameter ``q0 = p_core(0) / p_scale``.
    """
    L = inputs.L
    Lfour = inputs.Lfour
    w0 = inputs.w0
    dJ0 = inputs.delta_J0
    n_cap = inputs.n_capillaries
    traj = jacket_run.traj
    p_sc = max(float(p_scale), 50.0)
    mu_scale = max(float(mu_gas_scale), 0.0)

    A0, _ = core_channel_conductance_factor(inputs.r0, inputs.rings[0].Rc0, n_cap)
    A0 = float(A0)

    def ode(zm, ym, pm):
        if cancel_event is not None and cancel_event.is_set():
            raise ComputationCancelled()
        yj = traj(zm)
        w = np.maximum(yj[1], 1e-12 * w0)
        r = np.sqrt(np.maximum((yj[2] - dJ0) / w, 1e-16 * inputs.r0**2))
        T = np.maximum(yj[3], 200.0)
        Rc1 = np.maximum(np.asarray(Rc1_fn(zm), dtype=float), 0.0)
        A_free, r_eff4 = core_channel_conductance_factor(r, Rc1, n_cap)
        mu_g = mu_scale * sutherland_air_viscosity(T)
        inv_c = (8.0 * mu_g) / (math.pi * r_eff4)
        p0_abs = max(p_atm + float(pm[0]) * p_sc, 1e3)
        Phi = A0 * w0 * (p0_abs / p_atm)
        p_abs = np.maximum(p_atm + ym[0] * p_sc, 1e3)
        dp_dz = inv_c * (A_free * w - Phi * (T / T_room) * (p_atm / p_abs))
        return (dp_dz / p_sc)[None, :]

    def bc(ya, yb, pm):
        yjL = traj.state(L)
        wL = max(float(yjL[1]), 1e-12 * w0)
        rL = math.sqrt(max((float(yjL[2]) - dJ0) / wL, 1e-16 * inputs.r0**2))
        Rc1L = float(np.atleast_1d(Rc1_fn(np.array([L])))[0])
        A_L, r_eff4_L = core_channel_conductance_factor(rL, Rc1L, n_cap)
        mu0 = mu_scale * float(sutherland_air_viscosity(T_room))
        inv_c_L = (8.0 * mu0) / (math.pi * float(r_eff4_L))
        p0_abs = max(p_atm + float(pm[0]) * p_sc, 1e3)
        Phi = A0 * w0 * (p0_abs / p_atm)
        pL_req = hanging_cane_exit_gauge_pressure(
            Phi, inv_c_L, float(A_L), wL, L_cane, p_atm=p_atm
        )
        return np.array([ya[0] - pm[0], yb[0] - pL_req / p_sc])

    z_mesh = _make_bvp_mesh(L, Lfour)
    sol = None
    for q0_init in (0.05, 0.5, 1.0):
        y_init = (q0_init * (1.0 - 0.5 * z_mesh / L))[None, :]
        cand = solve_bvp(
            ode, bc, z_mesh, y_init, p=np.array([q0_init]), tol=1e-6, max_nodes=4000
        )
        if cand.success:
            sol = cand
            break

    if sol is None:
        def _zero_fn(z):
            return np.zeros_like(z, dtype=float) if np.ndim(z) else 0.0

        return TopBlockedCoreRun(
            ok=False,
            p_fn=_zero_fn,
            P_core_0=0.0,
            P_core_L=0.0,
            message="Top-blocked core pressure BVP failed to converge.",
        )

    def p_fn(z):
        z_arr = np.atleast_1d(np.asarray(z, dtype=float))
        zc = np.clip(z_arr, 0.0, L)
        vals = sol.sol(zc)[0] * p_sc
        return float(vals[0]) if np.ndim(z) == 0 else vals

    return TopBlockedCoreRun(
        ok=True,
        p_fn=p_fn,
        P_core_0=float(sol.sol(0.0)[0] * p_sc),
        P_core_L=float(sol.sol(L)[0] * p_sc),
    )


def solve_capillaries_top_blocked(
    jacket_run: JacketRun,
    inputs: SimulationInputs,
    materials: MaterialSet,
    L_cane: float,
    p_scales: Sequence[float],
    *,
    p_core_fn: float | Callable[[np.ndarray], np.ndarray] = 0.0,
    p_atm: float = DEFAULT_P_ATM_PA,
    T_room: float = DEFAULT_T_ROOM_K,
    mu_gas_scale: float = 1.0,
    cancel_event=None,
) -> TopBlockedCapillariesRun:
    """Solve the coupled ``2N``-state + ``N``-param top-blocked capillary BVP.

    Normalized state layout per ring ``i`` in ``0 .. N-1``:

    * ``y[2*i]   = s_i(z) = (u_{c,i} - Delta_{c0,i}) / (r_{c0,i}^2 w_0) = S_{ce,i}^2``
    * ``y[2*i+1] = q_i(z) = p_i(z) / p_scale_i``
    * parameter ``p[i] = p_i(0) / p_scale_i``
    """
    nb = inputs.nb_nested
    w0 = inputs.w0
    L = inputs.L
    Lfour = inputs.Lfour
    traj = jacket_run.traj
    mu_scale = max(float(mu_gas_scale), 0.0)

    rc0 = np.array([ring.rc0 for ring in inputs.rings], dtype=float)
    Rc0 = np.array([ring.Rc0 for ring in inputs.rings], dtype=float)
    dc0 = np.array([inputs.delta_c0(i) for i in range(nb)], dtype=float)
    rc0_sq_w0 = rc0**2 * w0
    A0 = np.array(
        [
            math.pi * (rc0[i] ** 2 - (Rc0[i + 1] ** 2 if i + 1 < nb else 0.0))
            for i in range(nb)
        ],
        dtype=float,
    )
    p_sc = np.maximum(np.asarray(p_scales, dtype=float), 50.0)
    if p_sc.size != nb:
        raise ValueError(f"p_scales length {p_sc.size} != nb_nested {nb}")

    if callable(p_core_fn):
        eval_pcore = p_core_fn
    else:
        p_const = float(p_core_fn)

        def eval_pcore(zm):
            return np.full_like(zm, p_const, dtype=float)

    def ode(zm, ym, pm):
        if cancel_event is not None and cancel_event.is_set():
            raise ComputationCancelled()
        yj = traj(zm)
        w = np.maximum(yj[1], 1e-12 * w0)
        T = np.maximum(yj[3], 200.0)
        mu_g = mu_scale * sutherland_air_viscosity(T)
        p_ext = np.asarray(eval_pcore(zm), dtype=float)
        dy = np.empty_like(ym)

        rc2 = np.empty((nb, zm.size), dtype=float)
        Rc2 = np.empty((nb, zm.size), dtype=float)
        p_abs = np.empty((nb, zm.size), dtype=float)
        for i in range(nb):
            si = np.maximum(ym[2 * i], 1e-6)
            rc2[i] = si * rc0_sq_w0[i] / w
            Rc2[i] = (si * rc0_sq_w0[i] + dc0[i]) / w
            p_abs[i] = np.maximum(p_atm + ym[2 * i + 1] * p_sc[i], 1e3)

        for i in range(nb):
            p_i = ym[2 * i + 1] * p_sc[i]
            p_out = p_ext if i == 0 else ym[2 * (i - 1) + 1] * p_sc[i - 1]
            dp = p_i - p_out
            r2 = rc2[i]
            R2 = Rc2[i]
            ri = np.sqrt(r2)
            Ri = np.sqrt(R2)
            mu_i = materials.rings[i].viscosity.vector(T)
            gam_i = materials.rings[i].gamma.vector(T)
            du_dz = (
                dp * r2 * R2 - gam_i * ri * Ri * (ri + Ri)
            ) / (mu_i * np.maximum(R2 - r2, 1e-30))
            dy[2 * i] = du_dz / rc0_sq_w0[i]

            if i + 1 < nb:
                R_in2 = Rc2[i + 1]
                kappa = np.clip(np.sqrt(R_in2 / np.maximum(r2, 1e-30)), 0.0, 0.9999)
                phi = tangent_annulus_conductance_factor(kappa)
                A_free = math.pi * np.maximum(r2 - R_in2, 1e-24)
            else:
                phi = 1.0
                A_free = math.pi * r2

            p0_abs = max(p_atm + float(pm[i]) * p_sc[i], 1e3)
            Phi_i = A0[i] * w0 * (p0_abs / p_atm)
            inv_c = (8.0 * mu_g) / (math.pi * np.maximum(r2**2 * phi, 1e-40))
            dp_dz = inv_c * (
                A_free * w - Phi_i * (T / T_room) * (p_atm / p_abs[i])
            )
            dy[2 * i + 1] = dp_dz / p_sc[i]
        return dy

    def bc(ya, yb, pm):
        res = np.empty(3 * nb, dtype=float)
        wL = max(float(traj.state(L)[1]), 1e-12 * w0)
        mu0 = mu_scale * float(sutherland_air_viscosity(T_room))
        rc2L = np.array(
            [max(float(yb[2 * i]), 1e-6) * rc0_sq_w0[i] / wL for i in range(nb)],
            dtype=float,
        )
        Rc2L = np.array(
            [
                (max(float(yb[2 * i]), 1e-6) * rc0_sq_w0[i] + dc0[i]) / wL
                for i in range(nb)
            ],
            dtype=float,
        )
        for i in range(nb):
            res[3 * i] = ya[2 * i] - 1.0
            res[3 * i + 1] = ya[2 * i + 1] - pm[i]
            if i + 1 < nb:
                kappaL = min(
                    max(math.sqrt(Rc2L[i + 1] / max(rc2L[i], 1e-30)), 0.0),
                    0.9999,
                )
                phiL = float(tangent_annulus_conductance_factor(kappaL))
                A_L = math.pi * max(rc2L[i] - Rc2L[i + 1], 1e-24)
            else:
                phiL = 1.0
                A_L = math.pi * rc2L[i]
            inv_c_L = (8.0 * mu0) / (
                math.pi * max(rc2L[i] ** 2 * phiL, 1e-40)
            )
            p0_abs = max(p_atm + float(pm[i]) * p_sc[i], 1e3)
            Phi_i = A0[i] * w0 * (p0_abs / p_atm)
            pL_req = hanging_cane_exit_gauge_pressure(
                Phi_i, inv_c_L, A_L, wL, L_cane, p_atm=p_atm
            )
            res[3 * i + 2] = yb[2 * i + 1] - pL_req / p_sc[i]
        return res

    z_mesh = _make_bvp_mesh(L, Lfour)
    sol = None
    last_msg = ""
    for q0_val in (0.5, 1.0, 0.1):
        y_init = np.empty((2 * nb, z_mesh.size), dtype=float)
        for i in range(nb):
            y_init[2 * i] = 1.0
            y_init[2 * i + 1] = q0_val * (1.0 - 0.5 * z_mesh / L)
        p_init = np.full(nb, q0_val, dtype=float)
        cand = solve_bvp(
            ode, bc, z_mesh, y_init, p=p_init, tol=1e-5, max_nodes=4000
        )
        if cand.success:
            sol = cand
            break
        last_msg = str(cand.message)

    if sol is None:
        return TopBlockedCapillariesRun(
            ok=False,
            status=SimulationStatus.DIVERGED,
            capillary_runs=(),
            p_cap_fns=(),
            P_cap_0=(),
            P_cap_L=(),
            message=(
                "Top-blocked capillary BVP failed to converge: "
                f"{last_msg or 'collocation did not reach tolerance.'}"
            ),
        )

    # Validate positivity, blow-up, and strict nesting along the trajectory.
    z_chk = np.linspace(0.0, L, 201)
    y_chk = sol.sol(z_chk)
    w_chk = np.maximum(traj(z_chk)[1], 1e-12 * w0)
    rc_chk: list[np.ndarray] = []
    Rc_chk: list[np.ndarray] = []
    for i in range(nb):
        s_i = y_chk[2 * i]
        if not np.all(np.isfinite(s_i)) or np.min(s_i) <= 1e-6:
            return TopBlockedCapillariesRun(
                ok=False,
                status=SimulationStatus.CAPILLARY_COLLAPSE,
                capillary_runs=(),
                p_cap_fns=(),
                P_cap_0=(),
                P_cap_L=(),
                ring=i + 1,
                message=f"Capillary ring {i + 1} collapsed during top-blocked draw.",
            )
        uc_i = s_i * rc0_sq_w0[i] + dc0[i]
        Rc_i = np.sqrt(np.maximum(uc_i / w_chk, 0.0))
        rc_i = np.sqrt(np.maximum((uc_i - dc0[i]) / w_chk, 0.0))
        if np.max(Rc_i) > 10.0 * Rc0[i]:
            return TopBlockedCapillariesRun(
                ok=False,
                status=SimulationStatus.CAPILLARY_BLOWUP,
                capillary_runs=(),
                p_cap_fns=(),
                P_cap_0=(),
                P_cap_L=(),
                ring=i + 1,
                message=f"Capillary ring {i + 1} inflated past 10 Rc0.",
            )
        rc_chk.append(rc_i)
        Rc_chk.append(Rc_i)

    for i in range(nb - 1):
        if np.any(Rc_chk[i + 1] >= rc_chk[i]):
            return TopBlockedCapillariesRun(
                ok=False,
                status=SimulationStatus.CAPILLARY_BLOWUP,
                capillary_runs=(),
                p_cap_fns=(),
                P_cap_0=(),
                P_cap_L=(),
                ring=i + 2,
                message=(
                    f"Nested capillary ring {i + 2} contacted ring {i + 1} "
                    "inner wall during top-blocked draw."
                ),
            )

    cap_runs: list[CapillaryRun] = []
    p_fns: list[Callable[[np.ndarray], np.ndarray]] = []
    p0_list: list[float] = []
    pL_list: list[float] = []
    for i in range(nb):
        adapter = _BvpRingFluxSolution(sol, i, rc0_sq_w0[i], dc0[i])
        uc_end = float(adapter.sol(L)[0, 0])
        cap_runs.append(
            CapillaryRun(
                ok=True,
                status=SimulationStatus.SUCCESS,
                event_name=None,
                z_stop=L,
                traj=DenseTrajectory([(L, adapter)], n_state=1),
                uc_end=uc_end,
                nfev=int(sol.niter),
                used_radau=False,
                ring=i,
            )
        )
        scale_i = float(p_sc[i])
        state_p = 2 * i + 1

        def _make_p_fn(idx: int, sc: float):
            def _eval(z_arr):
                zc = np.clip(np.asarray(z_arr, dtype=float), 0.0, L)
                return sol.sol(zc)[idx] * sc

            return _eval

        p_fns.append(_make_p_fn(state_p, scale_i))
        p0_list.append(float(sol.sol(0.0)[state_p] * scale_i))
        pL_list.append(float(sol.sol(L)[state_p] * scale_i))

    return TopBlockedCapillariesRun(
        ok=True,
        status=SimulationStatus.SUCCESS,
        capillary_runs=tuple(cap_runs),
        p_cap_fns=tuple(p_fns),
        P_cap_0=tuple(p0_list),
        P_cap_L=tuple(pL_list),
    )


# --------------------------------------------------------------------------
# Unreduced (5 + 2*N) transcription for parity testing
# --------------------------------------------------------------------------


def unreduced_atol(n_nested: int):
    """Absolute tolerances of the unreduced ``(5 + 2 N)`` system."""
    return np.array(
        [1e-12, 1e-15, 1e-20, 1e-20, 1e-9] + [1e-22] * (2 * n_nested)
    )


def rhs_unreduced(
    inputs: SimulationInputs, materials: MaterialSet, delta_p: Sequence
):
    """RHS of the unreduced ``(5 + 2*N_nested)`` system.

    Faithful transcription of ``RK_perso7/9/11.m`` (with the ``273.15``
    K offsets and the ``viscosity_3`` ring-3 fix).  State layout:
    ``[tau, w, R2w, r2w, T, Rc2w_1, rc2w_1, ..., Rc2w_N, rc2w_N]``
    with ``d(r2w)/dz = d(R2w)/dz`` and ``d(rc2w_i)/dz = d(Rc2w_i)/dz``.
    """
    model = JacketModel(inputs, materials)
    dPs = tuple(float(d) for d in delta_p)
    n_nested = inputs.nb_nested
    if len(dPs) != n_nested:
        raise ValueError(
            f"expected {n_nested} pressure differences, got {len(dPs)}"
        )
    floors = [
        (1e-16 * ring.Rc0**2, 1e-16 * ring.rc0**2)
        for ring in inputs.rings
    ]

    def rhs(z, y):
        try:
            tau = float(y[0])
            w = max(float(y[1]), model._w_floor)
            R2 = max(float(y[2]) / w, model._R2_floor)
            r2 = max(float(y[3]) / w, model._r2_floor)
            T = float(y[4])
            # ---- jacket (RK_perso.m transcription) ----
            dtaudz, dwdz, dR2w, dTdz = _jacket_derivatives(
                model, z, tau, w, R2, r2, T
            )
            out = [dtaudz, dwdz, dR2w, dR2w, dTdz]
            # ---- capillaries (RK_perso7/9/11 transcription) ----
            for i in range(n_nested):
                Rc2_floor_i, rc2_floor_i = floors[i]
                Rc2 = max(float(y[5 + 2 * i]) / w, Rc2_floor_i)
                rc2 = max(float(y[6 + 2 * i]) / w, rc2_floor_i)
                mu_i = materials.rings[i].viscosity(T)
                gam_i = materials.rings[i].gamma(T)
                duc = _annulus_flux_rhs(dPs[i], Rc2, rc2, mu_i, gam_i)
                out.append(duc)
                out.append(duc)
            return out
        except (ArithmeticError, ValueError):
            return [_HUGE] * (5 + 2 * n_nested)

    return rhs
