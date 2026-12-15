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
from scipy.integrate import solve_ivp

from src.materials import MaterialSet
from src.models import (
    DEFAULT_CANE_C_SQUEEZE,
    DEFAULT_CANE_F_ENCLOSURE,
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
    "CoupledCaneModel",
    "CoupledCaneRun",
    "DenseTrajectory",
    "JacketModel",
    "JacketRun",
    "assemble_simulation_result",
    "compute_schultz_davis_velocity_split",
    "ellipse_perimeter_ramanujan",
    "elliptical_wall_and_axes",
    "rhs_unreduced",
    "silica_wall_ir_transmittance",
    "solve_cane_coupled",
    "solve_capillary",
    "solve_jacket",
    "solve_ring_ellipticities",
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
    duJdz = _annulus_flux_rhs(model.Pcore, R2, r2, mu, gam)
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
    ) -> None:
        self.inputs = inputs
        self.m = materials
        self.R0 = inputs.R0
        self.r0 = inputs.r0
        self.w0 = inputs.w0
        self.dJ0 = inputs.delta_J0
        self.Pcore = inputs.Pcore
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
    ) -> None:
        ring = inputs.rings[ring_index]
        self.ring_index = int(ring_index)
        self.Rc0 = ring.Rc0
        self.rc0 = ring.rc0
        self.w0 = inputs.w0
        self.Lfour = inputs.Lfour
        self.dc0 = inputs.delta_c0(ring_index)
        self.dP = float(delta_p)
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
            val = _annulus_flux_rhs(self.dP, Rc2, rc2, mu, gam)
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
    *,
    prefer_radau: bool = False,
):
    """Integrate one segment with DOP853 (+ Radau fallback) or direct Radau."""
    if t1 <= t0:
        raise ValueError(f"empty segment [{t0}, {t1}]")
    if prefer_radau:
        sol_r = solve_ivp(
            rhs,
            (t0, t1),
            y0,
            method="BDF",
            rtol=rtol,
            atol=atol,
            dense_output=True,
            events=events,
        )
        if sol_r.status in (0, 1):
            return sol_r, True
        sol_rad = solve_ivp(
            rhs,
            (t0, t1),
            y0,
            method="Radau",
            rtol=rtol,
            atol=atol,
            dense_output=True,
            events=events,
        )
        return sol_rad, True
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
    *,
    prefer_radau: bool = False,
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
            rhs,
            events,
            t0,
            t1,
            y_curr,
            rtol,
            atol,
            cancel_event,
            prefer_radau=prefer_radau,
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
    t_cap_z: Sequence[np.ndarray] = (),
    w_cap_z: Sequence[np.ndarray] = (),
    ellipticity_z: Sequence[np.ndarray] = (),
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
        T_cap_z=tuple(np.asarray(a, dtype=float) for a in t_cap_z),
        w_cap_z=tuple(np.asarray(a, dtype=float) for a in w_cap_z),
        ellipticity_z=tuple(np.asarray(a, dtype=float) for a in ellipticity_z),
    )


# --------------------------------------------------------------------------
# Two-Zone Non-Slender physics (Stage-1 ambient cane drawing, 1-3 rings)
# --------------------------------------------------------------------------

#: Canonical fused-silica two-band IR constants (Myers 1989; Xue et al. 2007).
_SILICA_FRESNEL_R = 0.034  # normal silica-air reflectance (n ~ 1.45)
_SILICA_F_NIR = 0.55       # semi-transparent band fraction (lambda < 4.5 um)
_SILICA_K_NIR = 10.0       # m^-1 (weak near-IR absorption)
_SILICA_K_FIR = 4000.0     # m^-1 (opaque far-IR absorption above 4.5 um)
_INTERNAL_CONVECTION_FRAC = 0.25  # stagnant bore gas h_int / N_heat
_NESTED_SQUEEZE_COUPLING = 0.15   # single-tangent nested ring squeezing ratio
_MAX_ELLIPTICITY = 10.0           # overflow guard on pathological draws


def silica_wall_ir_transmittance(
    thickness_m: float | np.ndarray,
    *,
    R_fresnel: float = _SILICA_FRESNEL_R,
    f_nir: float = _SILICA_F_NIR,
    k_nir: float = _SILICA_K_NIR,
    k_fir: float = _SILICA_K_FIR,
) -> float | np.ndarray:
    """Two-band Beer-Lambert + Fresnel IR transmittance of a silica wall.

    Models normal transmission through a silica wall of thickness
    ``thickness_m`` [m] bounded by two glass-air interfaces (Myers 1989;
    Xue et al., IJHMT 2007):

    .. math::
        \\tau_{\\mathrm{IR}}(t) = (1 - R_F)^2
        \\left[f_{\\mathrm{NIR}} e^{-\\kappa_{\\mathrm{NIR}} t}
        + (1 - f_{\\mathrm{NIR}}) e^{-\\kappa_{\\mathrm{FIR}} t}\\right].

    Reduces identically to ``1.0`` when ``thickness_m = 0`` and
    ``R_fresnel = 0``.
    """
    t_in = np.asarray(thickness_m, dtype=float)
    t = np.maximum(t_in, 0.0)
    rf = float(np.clip(R_fresnel, 0.0, 1.0))
    fn = float(np.clip(f_nir, 0.0, 1.0))
    val = ((1.0 - rf) ** 2) * (
        fn * np.exp(-float(k_nir) * t)
        + (1.0 - fn) * np.exp(-float(k_fir) * t)
    )
    return float(val) if t_in.ndim == 0 else val


def ellipse_perimeter_ramanujan(
    a: float | np.ndarray,
    b: float | np.ndarray,
) -> float | np.ndarray:
    """Ellipse perimeter via Ramanujan's second approximation (< 1e-8 for a/b<=4)."""
    a_arr = np.maximum(np.asarray(a, dtype=float), 0.0)
    b_arr = np.maximum(np.asarray(b, dtype=float), 0.0)
    scalar = a_arr.ndim == 0 and b_arr.ndim == 0
    s = a_arr + b_arr
    s_safe = np.where(s > 0.0, s, 1.0)
    h = np.where(s > 0.0, ((a_arr - b_arr) / s_safe) ** 2, 0.0)
    denom = 10.0 + np.sqrt(np.maximum(4.0 - 3.0 * h, 0.0))
    perim = math.pi * s * (1.0 + (3.0 * h) / denom)
    return float(perim) if scalar else perim


def elliptical_wall_and_axes(
    Rc: float | np.ndarray,
    rc: float | np.ndarray,
    e: float | np.ndarray,
) -> tuple[
    float | np.ndarray,
    float | np.ndarray,
    float | np.ndarray,
    float | np.ndarray,
    float | np.ndarray,
]:
    """Equal-area ovoid semi-axes and area-conserved wall thickness [m].

    Given circular equivalent radii ``(Rc, rc)`` and azimuthal/radial aspect
    ratio ``e = a_in / b_in >= 1``, returns
    ``(a_in, b_in, t_ell, a_out, b_out)`` where:

    * ``a_in = rc * sqrt(e)`` (azimuthal bore semi-axis),
    * ``b_in = rc / sqrt(e)`` (radial bore semi-axis),
    * ``P(a_in + t_ell/2, b_in + t_ell/2) * t_ell = pi * (Rc^2 - rc^2)``,
    * ``a_out = a_in + t_ell``, ``b_out = b_in + t_ell``.

    At ``e = 1.0`` this reproduces ``t_ell == Rc - rc`` to machine precision.
    """
    Rc_a = np.maximum(np.asarray(Rc, dtype=float), 0.0)
    rc_a = np.maximum(np.asarray(rc, dtype=float), 0.0)
    e_a = np.maximum(np.asarray(e, dtype=float), 1.0)
    scalar = Rc_a.ndim == 0 and rc_a.ndim == 0 and e_a.ndim == 0
    sqrt_e = np.sqrt(e_a)
    a_in = rc_a * sqrt_e
    b_in = rc_a / sqrt_e
    area = math.pi * np.maximum(Rc_a**2 - rc_a**2, 0.0)
    t = np.maximum(Rc_a - rc_a, 0.0)
    for _ in range(4):
        p_mid = ellipse_perimeter_ramanujan(a_in + 0.5 * t, b_in + 0.5 * t)
        p_safe = np.where(p_mid > 0.0, p_mid, 1.0)
        t = np.where(p_mid > 0.0, area / p_safe, 0.0)
    a_out = a_in + t
    b_out = b_in + t
    if scalar:
        return (
            float(a_in),
            float(b_in),
            float(t),
            float(a_out),
            float(b_out),
        )
    return a_in, b_in, t, a_out, b_out


class CoupledCaneModel:
    """Coupled ``(4 + 2*N)``-state Two-Zone Non-Slender ambient cane model.

    State vector layout for ``N = inputs.nb_nested`` in ``1..3``:
    ``y = [tau, w_bar, u_J, T_J, u_{c,0}, T_{c,0}, ..., u_{c,N-1}, T_{c,N-1}]``
    where ``u_J = R^2 w_bar`` and ``u_{c,i} = R_{c,i}^2 w_{c,i}`` with
    ``w_{c,i}(z) = w_bar(z) * w_ratio_i(z)``.

    Implements:
    * Layer 1A: total-glass tension load sharing across jacket + all rings,
    * Layer 1B: chained two-band IR radiative shielding ``T_J -> T_{c,1} -> ...``,
    * Layer 2A: non-slender free-surface slope curvature ``(1 + R'^2)^(-1/2)``
      plus optional Schultz-Davis radial velocity ratios ``w_ratio_fns``.
    """

    def __init__(
        self,
        inputs: SimulationInputs,
        materials: MaterialSet,
        *,
        f_enclosure: float = DEFAULT_CANE_F_ENCLOSURE,
        w_ratio_fns: Sequence[Callable[[float], float]] | None = None,
        enable_load_share: bool = True,
        enable_shielding: bool = True,
        enable_nonslender_curv: bool = True,
    ) -> None:
        self.inputs = inputs
        self.m = materials
        self.nb = inputs.nb_nested
        self.n_cap = inputs.n_capillaries
        self.R0 = inputs.R0
        self.r0 = inputs.r0
        self.w0 = inputs.w0
        self.dJ0 = inputs.delta_J0
        self.dc0 = tuple(inputs.delta_c0(i) for i in range(self.nb))
        self.Rc0 = tuple(ring.Rc0 for ring in inputs.rings)
        self.rc0 = tuple(ring.rc0 for ring in inputs.rings)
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
        self.f_enclosure = float(np.clip(f_enclosure, 0.0, 1.0))
        self.w_ratio_fns = tuple(w_ratio_fns) if w_ratio_fns is not None else ()
        self.enable_load_share = bool(enable_load_share)
        self.enable_shielding = bool(enable_shielding)
        self.enable_nonslender_curv = bool(enable_nonslender_curv)

        self._w_floor = 1e-12 * inputs.w0
        self._R2_floor = 1e-16 * inputs.R0**2
        self._r2_floor = 1e-16 * inputs.r0**2
        self._Rc2_floor = tuple(1e-16 * r_o**2 for r_o in self.Rc0)
        self._rc2_floor = tuple(1e-16 * r_i**2 for r_i in self.rc0)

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

    def w_ratio(self, ring_idx: int, z: float) -> float:
        """Evaluated velocity ratio ``w_{c,i}(z) / w_bar(z)`` (> 0)."""
        if ring_idx < len(self.w_ratio_fns):
            val = float(self.w_ratio_fns[ring_idx](z))
            if math.isfinite(val) and val > 0.1:
                return val
        return 1.0

    def atol(self) -> np.ndarray:
        """Per-state absolute tolerances scaled to avoid stiff over-refinement."""
        u_cap_atols = []
        for i in range(self.nb):
            u_scale = max(self.Rc0[i] ** 2 * self.w0, 1e-18)
            u_tol = (
                min(CAPILLARY_ATOL, 1e-12 * u_scale)
                if u_scale < 1e-10
                else 1e-18
            )
            u_cap_atols.extend([u_tol, 1e-7])
        return np.array(
            [1e-10, 1e-13, 1e-18, 1e-7] + u_cap_atols,
            dtype=float,
        )

    def y0(self, tau0: float) -> np.ndarray:
        """Initial state vector at ``z = 0`` for a trial ``tau0`` [N]."""
        vals: list[float] = [
            float(tau0),
            self.w0,
            self.R0**2 * self.w0,
            self.T0,
        ]
        for i in range(self.nb):
            vals.append(self.Rc0[i] ** 2 * self.w0)
            vals.append(self.T0)
        return np.array(vals, dtype=float)

    def rhs(self, z: float, y):
        """Guarded RHS of the coupled ``(4 + 2*N)``-state system."""
        n_state = 4 + 2 * self.nb
        try:
            for k in range(n_state):
                if not math.isfinite(float(y[k])):
                    return (_HUGE,) * n_state
            tau = float(y[0])
            w_bar = max(float(y[1]), self._w_floor)
            uJ = float(y[2])
            TJ = float(y[3])
            R2 = max(uJ / w_bar, self._R2_floor)
            r2 = max((uJ - self.dJ0) / w_bar, self._r2_floor)
            R = math.sqrt(R2)
            r = math.sqrt(r2)
            R2 = R * R
            r2 = r * r
            areaJ = R2 - r2

            muJ = self.m.viscosity(TJ)
            gamJ = self.m.gamma(TJ)
            rhoJ = self.m.rho(TJ)
            cpJ = self.m.cp(TJ)

            w_caps = []
            Rc2s = []
            rc2s = []
            Rcs = []
            rcs = []
            Tcs = []
            mucs = []
            gamcs = []
            cap_stiff = 0.0
            cap_area_sum = 0.0
            for i in range(self.nb):
                uc_i = float(y[4 + 2 * i])
                Tc_i = float(y[5 + 2 * i]) if self.enable_shielding else TJ
                wc_i = max(w_bar * self.w_ratio(i, z), self._w_floor)
                Rc2_i = max(uc_i / wc_i, self._Rc2_floor[i])
                rc2_i = max((uc_i - self.dc0[i]) / wc_i, self._rc2_floor[i])
                Rc_i = math.sqrt(Rc2_i)
                rc_i = math.sqrt(rc2_i)
                Rc2_i = Rc_i * Rc_i
                rc2_i = rc_i * rc_i
                area_i = Rc2_i - rc2_i
                mu_i = self.m.rings[i].viscosity(Tc_i)
                gam_i = self.m.rings[i].gamma(Tc_i)
                w_caps.append(wc_i)
                Rc2s.append(Rc2_i)
                rc2s.append(rc2_i)
                Rcs.append(Rc_i)
                rcs.append(rc_i)
                Tcs.append(Tc_i)
                mucs.append(mu_i)
                gamcs.append(gam_i)
                cap_stiff += mu_i * area_i
                cap_area_sum += area_i

            # Layer 1A: total-cross-section tension load sharing
            stiff_tot = muJ * areaJ + (
                self.n_cap * cap_stiff if self.enable_load_share else 0.0
            )
            dwdz = tau / (3.0 * math.pi * stiff_tot)

            # Layer 2A: non-slender outer-jacket curvature factor
            duJdz_slender = _annulus_flux_rhs(0.0, R2, r2, muJ, gamJ)
            if self.enable_nonslender_curv:
                R_prime = (duJdz_slender - R2 * dwdz) / (2.0 * R * w_bar)
                curv_fac = 1.0 / math.sqrt(1.0 + R_prime * R_prime)
            else:
                curv_fac = 1.0
            duJdz = duJdz_slender * curv_fac

            area_tot = areaJ + (
                self.n_cap * cap_area_sum if self.enable_load_share else 0.0
            )
            dtaudz = (
                rhoJ * math.pi * area_tot * (w_bar * dwdz - self.g)
                - gamJ * math.pi * (duJdz - R2 * dwdz) / (2.0 * R * w_bar)
                - gamJ * math.pi * (duJdz - r2 * dwdz) / (2.0 * r * w_bar)
            )

            # Layer 1B: chained two-band radiative enclosure energy balance
            Ta = self.ambient(z)
            a_Ta = self.m.alpha(Ta) * (Ta**4)
            a_TJ = self.m.alpha(TJ) * (TJ**4)
            q_J_ext = (
                R * self.N_heat * (Ta - TJ)
                + R * self.sigma * (a_Ta - a_TJ)
            )

            if not self.enable_shielding:
                dTJdz = (2.0 * q_J_ext) / (areaJ * rhoJ * cpJ * w_bar)
                out: list[float] = [dtaudz, dwdz, duJdz, dTJdz]
                for i in range(self.nb):
                    duc_i = _annulus_flux_rhs(
                        0.0, Rc2s[i], rc2s[i], mucs[i], gamcs[i]
                    )
                    out.append(duc_i)
                    out.append(dTJdz)
            else:
                a_Text = self.m.alpha(self.Text_K) * (self.Text_K**4)
                h_int = _INTERNAL_CONVECTION_FRAC * self.N_heat
                a_Tcs = [self.m.alpha(Tc_i) * (Tc_i**4) for Tc_i in Tcs]
                q_in_caps = [0.0] * self.nb
                q_ex_caps = [0.0] * self.nb
                T_cum = 1.0
                F_i = self.f_enclosure
                for i in range(self.nb):
                    t_par = (
                        max(R - r, 0.0)
                        if i == 0
                        else max(Rcs[i - 1] - rcs[i - 1], 0.0)
                    )
                    T_cum *= float(silica_wall_ir_transmittance(t_par))
                    T_par = TJ if i == 0 else Tcs[i - 1]
                    a_Tpar = a_TJ if i == 0 else a_Tcs[i - 1]
                    q_rad_i = (
                        F_i * (T_cum * a_Ta + (1.0 - T_cum) * a_Tpar)
                        + (1.0 - F_i) * a_Text
                        - a_Tcs[i]
                    )
                    q_conv_i = h_int * (T_par - Tcs[i])
                    q_in_caps[i] = Rcs[i] * (q_conv_i + self.sigma * q_rad_i)
                    q_ex_caps[i] = Rcs[i] * (
                        q_conv_i
                        + self.sigma * F_i * (1.0 - T_cum) * (a_Tpar - a_Tcs[i])
                    )

                q_J_net = q_J_ext - self.n_cap * q_ex_caps[0]
                dTJdz = (2.0 * q_J_net) / (areaJ * rhoJ * cpJ * w_bar)
                out = [dtaudz, dwdz, duJdz, dTJdz]
                for i in range(self.nb):
                    duc_i = _annulus_flux_rhs(
                        0.0, Rc2s[i], rc2s[i], mucs[i], gamcs[i]
                    )
                    q_child = q_ex_caps[i + 1] if (i + 1 < self.nb) else 0.0
                    area_i = Rc2s[i] - rc2s[i]
                    rho_i = self.m.rho(Tcs[i])
                    cp_i = self.m.cp(Tcs[i])
                    dTc_i = (2.0 * (q_in_caps[i] - q_child)) / (
                        area_i * rho_i * cp_i * w_caps[i]
                    )
                    out.append(duc_i)
                    out.append(dTc_i)

            if not all(math.isfinite(v) and abs(v) <= _HUGE for v in out):
                return (_HUGE,) * n_state
            return tuple(out)
        except (ArithmeticError, ValueError):
            return (_HUGE,) * n_state

    def events_and_statuses(
        self,
    ) -> tuple[list, list[tuple[SimulationStatus, str, int | None]]]:
        """Terminal breakdown events for jacket and every nested ring."""
        dJ0 = self.dJ0
        R0sq = self.R0**2
        w0 = self.w0
        bore_floor = max(1e-12 * dJ0, _BORE_COLLAPSE_REL * self.r0**2 * w0)

        def j_collapse(z, y):
            return (y[2] - dJ0) - bore_floor

        def j_blowup(z, y):
            return 100.0 * R0sq * y[1] - y[2]

        def j_tension(z, y):
            return y[0] - 1e-9

        def j_vel_blowup(z, y):
            return 1e5 * w0 - y[1]

        def j_vel_collapse(z, y):
            return y[1] - 1e-3 * w0

        events: list = [
            j_collapse,
            j_blowup,
            j_tension,
            j_vel_blowup,
            j_vel_collapse,
        ]
        meta: list[tuple[SimulationStatus, str, int | None]] = [
            (SimulationStatus.JACKET_COLLAPSE, "jacket_collapse", None),
            (SimulationStatus.JACKET_BLOWUP, "jacket_blowup", None),
            (SimulationStatus.TENSION_LOSS, "tension_loss", None),
            (SimulationStatus.VELOCITY_BLOWUP, "velocity_blowup", None),
            (SimulationStatus.VELOCITY_COLLAPSE, "velocity_collapse", None),
        ]

        for i in range(self.nb):
            u_idx = 4 + 2 * i
            dc0_i = self.dc0[i]
            Rc0sq_i = self.Rc0[i] ** 2
            w_floor = self._w_floor

            def _make_cap_events(
                idx: int, dc0: float, rcsq: float, r_i: int, wf: float
            ):
                def c_collapse(z, y):
                    return (y[idx] - dc0) - 1e-12 * dc0

                def c_blowup(z, y):
                    w_i = max(float(y[1]) * self.w_ratio(r_i, float(z)), wf)
                    return 100.0 * rcsq * w_i - y[idx]

                return c_collapse, c_blowup

            ev_c, ev_b = _make_cap_events(u_idx, dc0_i, Rc0sq_i, i, w_floor)
            events.extend([ev_c, ev_b])
            meta.append(
                (
                    SimulationStatus.CAPILLARY_COLLAPSE,
                    f"capillary_{i + 1}_collapse",
                    i + 1,
                )
            )
            meta.append(
                (
                    SimulationStatus.CAPILLARY_BLOWUP,
                    f"capillary_{i + 1}_blowup",
                    i + 1,
                )
            )

        for ev in events:
            ev.terminal = True
            ev.direction = -1.0
        return events, meta

    def exact_axial_derivatives(
        self, z: np.ndarray, y_grid: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact algebraic ``(dw_bar/dz, dR/dz)`` along ``z``."""
        n = z.size
        dwdz = np.empty(n, dtype=float)
        dRdz = np.empty(n, dtype=float)
        for k in range(n):
            zk = float(z[k])
            yk = y_grid[:, k]
            dyk = self.rhs(zk, yk)
            w_k = max(float(yk[1]), self._w_floor)
            R2_k = max(float(yk[2]) / w_k, self._R2_floor)
            R_k = math.sqrt(R2_k)
            dwdz[k] = float(dyk[1])
            dRdz[k] = (float(dyk[2]) - R2_k * float(dyk[1])) / (2.0 * R_k * w_k)
        return dwdz, dRdz


@dataclass
class CoupledCaneRun:
    """Outcome of one coupled ``(4 + 2*N)``-state cane integration."""

    ok: bool
    status: SimulationStatus
    event_name: str | None
    ring: int | None
    z_stop: float
    traj: DenseTrajectory
    y_end: np.ndarray
    nfev: int
    used_radau: bool
    message: str = ""
    model: CoupledCaneModel | None = field(default=None, repr=False)


def solve_cane_coupled(
    model: CoupledCaneModel,
    tau0: float,
    *,
    rtol: float = DEFAULT_RTOL,
    cancel_event=None,
) -> CoupledCaneRun:
    """Integrate the coupled ``(4 + 2*N)``-state cane model with Radau."""
    events, meta = model.events_and_statuses()
    status_pairs = [(st, name) for st, name, _ in meta]
    ring_by_name = {name: r for _, name, r in meta}
    ok, status, event_name, z_stop, traj, y_end, nfev, used_radau, msg = (
        _integrate_piecewise(
            _checked_rhs(model.rhs, cancel_event),
            events,
            model.L,
            model.Lfour,
            model.y0(tau0),
            rtol,
            model.atol(),
            cancel_event,
            status_pairs,
            prefer_radau=model.enable_shielding,
        )
    )
    ring = ring_by_name.get(event_name) if event_name is not None else None
    return CoupledCaneRun(
        ok=ok,
        status=status,
        event_name=event_name,
        ring=ring,
        z_stop=z_stop,
        traj=traj,
        y_end=y_end,
        nfev=nfev,
        used_radau=used_radau,
        message=msg,
        model=model,
    )


def compute_schultz_davis_velocity_split(
    z: np.ndarray,
    R: np.ndarray,
    r: np.ndarray,
    w_bar: np.ndarray,
    dwdz: np.ndarray,
    dRdz: np.ndarray,
    Rc_rings: Sequence[np.ndarray],
    rc_rings: Sequence[np.ndarray],
    *,
    delta_max: float = 0.45,
    l_four: float | None = None,
) -> tuple[np.ndarray, ...]:
    """Schultz-Davis (1982) / Xue Eq. (16) ``O(eps^2)`` radial velocity split.

    Evaluates the flux-centered parabolic radial variation of axial velocity
    at each nested ring's tangent-wall radial centroid
    ``r_{ring,i} = r - sum_{k<i} t_{c,k} - R_{c,i}``:

    .. math::
        g_R(z) = \\frac{1}{2} R \\bar{w}_{zz} + 3 R' \\bar{w}_z, \\qquad
        \\frac{\\Delta w_{\\mathrm{raw},i}}{\\bar{w}}
        = \\frac{g_R}{2 R \\bar{w}}\\left(r_{\\mathrm{ring},i}^2
          - \\frac{R^2 + r^2}{2}\\right),

    smoothly bounded via ``delta_max * tanh(raw / delta_max)`` for strict
    positivity and tapered to ``1.0`` at the cold boundaries ``z = 0`` and
    ``z = z_end`` so ``w_{c,i}(0) = w_0`` and ``w_{c,i}(L) = V_f`` exactly.
    """
    z_arr = np.asarray(z, dtype=float)
    nb = len(Rc_rings)
    if z_arr.size < 3 or nb == 0:
        return tuple(np.ones_like(z_arr, dtype=float) for _ in range(nb))

    R_arr = np.maximum(np.asarray(R, dtype=float), 1e-12)
    r_arr = np.maximum(np.asarray(r, dtype=float), 0.0)
    w_arr = np.maximum(np.asarray(w_bar, dtype=float), 1e-15)
    dw_arr = np.asarray(dwdz, dtype=float)
    dR_arr = np.asarray(dRdz, dtype=float)
    if l_four is not None:
        hot = z_arr <= float(l_four)
        n_hot = int(np.count_nonzero(hot))
        if n_hot >= 3 and n_hot < z_arr.size:
            d2w_arr = np.zeros_like(dw_arr, dtype=float)
            d2w_hot = np.gradient(dw_arr[hot], z_arr[hot], edge_order=2)
            d2w_arr[hot] = d2w_hot
            dw_exit = float(dw_arr[hot][-1])
            if dw_exit > 1e-12:
                decay = np.clip(dw_arr[~hot] / dw_exit, 0.0, 1.0)
                d2w_arr[~hot] = float(d2w_hot[-1]) * decay
        else:
            d2w_arr = np.gradient(dw_arr, z_arr, edge_order=2)
    else:
        d2w_arr = np.gradient(dw_arr, z_arr, edge_order=2)

    g_R = 0.5 * R_arr * d2w_arr + 3.0 * dR_arr * dw_arr
    r2_mean = 0.5 * (R_arr**2 + r_arr**2)

    # Smooth cold-end boundary taper (exact 0 at z=0 and z=z_end, 1 in interior)
    span = float(z_arr[-1] - z_arr[0])
    margin = max(0.01 * span, 1e-12)
    left_arg = np.clip((z_arr - z_arr[0]) / margin, 0.0, 1.0)
    right_arg = np.clip((z_arr[-1] - z_arr) / margin, 0.0, 1.0)
    taper = (np.sin(0.5 * math.pi * left_arg) ** 2) * (
        np.sin(0.5 * math.pi * right_arg) ** 2
    )

    dmax = float(np.clip(delta_max, 1e-6, 0.9))
    ratios: list[np.ndarray] = []
    t_above = np.zeros_like(z_arr, dtype=float)
    for i in range(nb):
        Rc_i = np.maximum(np.asarray(Rc_rings[i], dtype=float), 0.0)
        rc_i = np.maximum(np.asarray(rc_rings[i], dtype=float), 0.0)
        r_ring = np.maximum(r_arr - t_above - Rc_i, 0.0)
        raw = (
            taper
            * (g_R / np.maximum(2.0 * R_arr * w_arr, 1e-30))
            * (r_ring**2 - r2_mean)
        )
        dw_rel = dmax * np.tanh(raw / dmax)
        ratios.append(1.0 + dw_rel)
        t_above = t_above + np.maximum(Rc_i - rc_i, 0.0)
    return tuple(ratios)


def solve_ring_ellipticities(
    z: np.ndarray,
    R: np.ndarray,
    r: np.ndarray,
    dRdz: np.ndarray,
    Rc_rings: Sequence[np.ndarray],
    rc_rings: Sequence[np.ndarray],
    w_cap_rings: Sequence[np.ndarray],
    T_cap_rings: Sequence[np.ndarray],
    materials: MaterialSet,
    *,
    c_squeeze: float = DEFAULT_CANE_C_SQUEEZE,
    c_circ: float = 1.0,
) -> tuple[np.ndarray, ...]:
    """Integrate Layer-3 ovoid/ellipticity ODE ``e_i(z) = a_i(z) / b_i(z)``.

    .. math::
        \\frac{de_i}{dz} = \\alpha_i(z)\\,e_i - \\beta_i(z)\\,(e_i - 1),
        \\qquad e_i(0) = 1.0,

    using an unconditionally stable exponential midpoint step.  Ring 1 feels
    direct jacket-to-core squeezing (``c_sq,1 = c_squeeze``), while free-hanging
    nested rings ``i >= 2`` feel weak single-tangent coupling
    (``0.15 * c_squeeze * Rc_i / rc_{i-1}``) and stronger Laplace circularization.
    Reduces identically to ``e_i(z) == 1.0`` when ``c_squeeze == 0`` or
    ``dRdz >= 0``.
    """
    z_arr = np.asarray(z, dtype=float)
    nb = len(Rc_rings)
    if z_arr.size == 0 or nb == 0:
        return tuple(np.ones_like(z_arr, dtype=float) for _ in range(nb))

    c_sq = max(float(c_squeeze), 0.0)
    if c_sq == 0.0:
        return tuple(np.ones_like(z_arr, dtype=float) for _ in range(nb))

    R_arr = np.maximum(np.asarray(R, dtype=float), 1e-12)
    r_arr = np.maximum(np.asarray(r, dtype=float), 1e-12)
    neg_slope = np.maximum(-np.asarray(dRdz, dtype=float), 0.0)
    dz_steps = np.diff(z_arr)

    out: list[np.ndarray] = []
    for i in range(nb):
        Rc_i = np.maximum(np.asarray(Rc_rings[i], dtype=float), 1e-12)
        w_i = np.maximum(np.asarray(w_cap_rings[i], dtype=float), 1e-15)
        T_i = np.asarray(T_cap_rings[i], dtype=float)
        mu_i = materials.rings[i].viscosity.vector(T_i)
        gam_i = materials.rings[i].gamma.vector(T_i)

        if i == 0:
            c_ring = c_sq
        else:
            rc_prev = np.maximum(
                np.asarray(rc_rings[i - 1], dtype=float), 1e-12
            )
            c_ring = (
                _NESTED_SQUEEZE_COUPLING
                * c_sq
                * np.clip(Rc_i / rc_prev, 0.0, 1.0)
            )
        alpha = (
            c_ring * (neg_slope / R_arr) * np.clip(Rc_i / r_arr, 0.0, 1.0)
        )
        beta = (
            max(float(c_circ), 0.0)
            * gam_i
            / np.maximum(mu_i * Rc_i * w_i, 1e-30)
        )

        e_arr = np.ones_like(z_arr, dtype=float)
        e_val = 1.0
        for k in range(dz_steps.size):
            h = float(dz_steps[k])
            if h <= 0.0:
                e_arr[k + 1] = e_val
                continue
            a_m = 0.5 * (float(alpha[k]) + float(alpha[k + 1]))
            b_m = 0.5 * (float(beta[k]) + float(beta[k + 1]))
            p_m = b_m - a_m
            ph = p_m * h
            if abs(ph) > 1e-7:
                # Guard exp(-ph) against overflow when a_m >> b_m
                exp_neg = math.exp(max(min(-ph, 50.0), -50.0))
                e_val = e_val * exp_neg + (b_m / p_m) * (1.0 - exp_neg)
            else:
                e_val = e_val + (b_m - p_m * e_val) * h
            e_val = min(max(e_val, 1.0), _MAX_ELLIPTICITY)
            e_arr[k + 1] = e_val
        out.append(e_arr)
    return tuple(out)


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
