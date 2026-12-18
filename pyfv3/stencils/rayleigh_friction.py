from ndsl import (
    NDSLRuntime,
    QuantityFactory,
    StencilFactory,
    constants,
)
from ndsl.constants import (
    I_DIM,
    I_INTERFACE_DIM,
    J_DIM,
    J_INTERFACE_DIM,
    K_DIM,
)
from ndsl.dsl.gt4py import PARALLEL, computation, interval, sqrt
from ndsl.dsl.typing import Float, FloatField, FloatFieldK
from ndsl.grid import GridData
from ndsl.stencils.c2l_ord import CubedToLatLon
from ndsl.typing import Communicator

from pyfv3.dycore_state import DycoreState
from pyfv3.stencils.ray_fast import compute_rf_vals

SDAY = Float(86400.0)
"""seconds per day, Fortran `sday` in Rayleigh_Friction/Rayleigh_Super"""
U000 = Float(4900.0)
"""scaling velocity squared, Fortran `u000` in Rayleigh_Friction"""


# ---------------------------------------------------------------------------
# Rayleigh_Friction (grid_type >= 4 branch, fv_dynamics.F90:1309-1445)
# ---------------------------------------------------------------------------


def compute_u2f(
    ua: FloatField,
    va: FloatField,
    w: FloatField,
    u2f: FloatField,
):
    """Kinetic energy of the A-grid wind on cell centers."""
    with computation(PARALLEL), interval(...):
        u2f = ua * ua + va * va + w * w


def conserve_kinetic_energy_as_heat(
    pt: FloatField,
    delz: FloatField,
    u2f: FloatField,
    pfull: FloatFieldK,
    dt: Float,
):
    """Convert damped kinetic energy to heat (conserve=.true. at the call site)."""
    from __externals__ import ptop, rcv, rf_cutoff, tau0

    with computation(PARALLEL), interval(...):
        if pfull < rf_cutoff:
            rf = compute_rf_vals(pfull, dt, rf_cutoff, tau0, ptop)
            delz = delz / pt
            pt = pt + 0.5 * u2f * rcv * (1.0 - 1.0 / (1.0 + rf * sqrt(u2f / U000)) ** 2)
            delz = delz * pt


def scale_u2f_by_rf(
    u2f: FloatField,
    pfull: FloatFieldK,
    dt: Float,
):
    """In-place rescale of u2f used by the wind damping."""
    from __externals__ import ptop, rf_cutoff, tau0

    with computation(PARALLEL), interval(...):
        if pfull < rf_cutoff:
            u2f = compute_rf_vals(pfull, dt, rf_cutoff, tau0, ptop) * sqrt(u2f / U000)


def damp_u(
    u: FloatField,
    u2f: FloatField,
    pfull: FloatFieldK,
):
    from __externals__ import rf_cutoff

    with computation(PARALLEL), interval(...):
        if pfull < rf_cutoff:
            u = u / (1.0 + 0.5 * (u2f[0, -1, 0] + u2f[0, 0, 0]))


def damp_v(
    v: FloatField,
    u2f: FloatField,
    pfull: FloatFieldK,
):
    from __externals__ import rf_cutoff

    with computation(PARALLEL), interval(...):
        if pfull < rf_cutoff:
            v = v / (1.0 + 0.5 * (u2f[-1, 0, 0] + u2f[0, 0, 0]))


def damp_w(
    w: FloatField,
    u2f: FloatField,
    pfull: FloatFieldK,
):
    from __externals__ import rf_cutoff

    with computation(PARALLEL), interval(...):
        if pfull < rf_cutoff:
            w = w / (1.0 + u2f)


# ---------------------------------------------------------------------------
# Rayleigh_Super (used in grid_type < 4 branch when RF_fast is off)
# ---------------------------------------------------------------------------


def super_u2f_damping_factor(
    u2f: FloatField,
    pfull: FloatFieldK,
    dt: Float,
):
    """Per-level Rayleigh damping factor stored in u2f"""
    from __externals__ import ptop, rf_cutoff, tau0

    with computation(PARALLEL), interval(...):
        if pfull < rf_cutoff:
            u2f = 1.0 / (1.0 + compute_rf_vals(pfull, dt, rf_cutoff, tau0, ptop))
        else:
            u2f = 1.0


def super_conserve_kinetic_energy_as_heat(
    pt: FloatField,
    ua: FloatField,
    va: FloatField,
    w: FloatField,
    u2f: FloatField,
    pfull: FloatFieldK,
):
    """Convert damped kinetic energy to heat (conserve=.true. at the call site)."""
    from __externals__ import rcv, rf_cutoff

    with computation(PARALLEL), interval(...):
        if pfull < rf_cutoff:
            pt = pt + 0.5 * (ua * ua + va * va + w * w) * (1.0 - u2f**2) * rcv


def super_damp_u(
    u: FloatField,
    u2f: FloatField,
    pfull: FloatFieldK,
):
    from __externals__ import rf_cutoff

    with computation(PARALLEL), interval(...):
        if pfull < rf_cutoff:
            u = 0.5 * (u2f[0, -1, 0] + u2f[0, 0, 0]) * u


def super_damp_v(
    v: FloatField,
    u2f: FloatField,
    pfull: FloatFieldK,
):
    from __externals__ import rf_cutoff

    with computation(PARALLEL), interval(...):
        if pfull < rf_cutoff:
            v = 0.5 * (u2f[-1, 0, 0] + u2f[0, 0, 0]) * v


def super_damp_w(
    w: FloatField,
    u2f: FloatField,
    pfull: FloatFieldK,
):
    from __externals__ import rf_cutoff

    with computation(PARALLEL), interval(...):
        if pfull < rf_cutoff:
            w = u2f * w


class RayleighFriction(NDSLRuntime):
    """
    Applies Rayleigh friction in place to u, v, w and converts the damped
    kinetic energy to heat in pt (and delz, non-hydrostatic).

    Used when `.not. RF_fast .and. tau > 0`

    Namelist:
        - tau [Float]: time scale (in days) for Rayleigh friction
        - rf_cutoff [Float]: pressure below which Rayleigh damping is applied

    Fortran name: Rayleigh_Friction.
    """

    def __init__(
        self,
        state: DycoreState,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        grid_data: GridData,
        comm: Communicator,
        grid_type: int,
        rf_cutoff: Float,
        tau: Float,
        ptop: Float,
    ):
        super().__init__(stencil_factory)
        grid_indexing = stencil_factory.grid_indexing

        self._rf_cutoff = Float(rf_cutoff)
        self._tau0 = Float(tau) * SDAY
        self._ptop = Float(ptop)
        self._rcv = Float(1.0) / (constants.CP_AIR - constants.RDGAS)

        self._cubed_to_latlon = CubedToLatLon(
            state,
            stencil_factory,
            quantity_factory,
            grid_data,
            grid_type,
            2,
            comm,
        )

        extended_origin = grid_indexing.origin_compute(add=(-1, -1, 0))
        extended_domain = grid_indexing.domain_compute(add=(2, 2, 0))
        origin = grid_indexing.origin_compute()
        domain = grid_indexing.domain_compute()

        self._ua = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])
        self._va = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])
        self._u2f = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])

        self._compute_u2f = stencil_factory.from_origin_domain(
            compute_u2f,
            origin=extended_origin,
            domain=extended_domain,
        )
        self._scale_u2f = stencil_factory.from_origin_domain(
            scale_u2f_by_rf,
            origin=extended_origin,
            domain=extended_domain,
            externals={
                "tau0": self._tau0,
                "rf_cutoff": self._rf_cutoff,
                "ptop": self._ptop,
            },
        )
        self._conserve_heat = stencil_factory.from_origin_domain(
            conserve_kinetic_energy_as_heat,
            origin=origin,
            domain=domain,
            externals={
                "tau0": self._tau0,
                "rf_cutoff": self._rf_cutoff,
                "ptop": self._ptop,
                "rcv": self._rcv,
            },
        )
        # u2f must be valid one halo out, which the extended-domain u2f
        # stencils above provide
        self._damp_u = stencil_factory.from_dims_halo(
            damp_u,
            compute_dims=[I_DIM, J_INTERFACE_DIM, K_DIM],
            externals={"rf_cutoff": self._rf_cutoff},
        )
        self._damp_v = stencil_factory.from_dims_halo(
            damp_v,
            compute_dims=[I_INTERFACE_DIM, J_DIM, K_DIM],
            externals={"rf_cutoff": self._rf_cutoff},
        )
        self._damp_w = stencil_factory.from_dims_halo(
            damp_w,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"rf_cutoff": self._rf_cutoff},
        )

    def __call__(
        self,
        u: FloatField,
        v: FloatField,
        w: FloatField,
        pt: FloatField,
        delz: FloatField,
        pfull: FloatFieldK,
        dt: Float,
    ) -> None:
        """
        Args:
            u (inout): D-grid zonal wind
            v (inout): D-grid meridional wind
            w (inout): vertical wind (non-hydrostatic)
            pt (inout): temperature
            delz (inout): delta-height (non-hydrostatic)
            pfull (in): reference layer pressure (Fortran pm)
            dt (in): absolute value of the full dynamics timestep (Fortran abs(bdt))
        """
        self._cubed_to_latlon(u, v, self._ua, self._va)
        self._compute_u2f(self._ua, self._va, w, self._u2f)
        self._conserve_heat(pt, delz, self._u2f, pfull, Float(dt))
        self._scale_u2f(self._u2f, pfull, Float(dt))
        self._damp_u(u, self._u2f, pfull)
        self._damp_v(v, self._u2f, pfull)
        self._damp_w(w, self._u2f, pfull)


class RayleighSuper(NDSLRuntime):
    """
    Applies Rayleigh friction in place to u, v, w with the per-level factor
    1/(1+rf(k)) and converts the damped kinetic energy to heat in pt

    Config:
        - tau [Float]: time scale (in days) for Rayleigh friction
        - rf_cutoff [Float]: pressure below which Rayleigh damping is applied

    Fortran name: Rayleigh_Super.
    """

    def __init__(
        self,
        state: DycoreState,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        grid_data: GridData,
        comm: Communicator,
        grid_type: int,
        rf_cutoff: Float,
        tau: Float,
        ptop: Float,
    ):
        super().__init__(stencil_factory)
        grid_indexing = stencil_factory.grid_indexing

        self._rf_cutoff = Float(rf_cutoff)
        self._tau0 = Float(tau) * SDAY
        self._ptop = Float(ptop)
        self._rcv = Float(1.0) / (constants.CP_AIR - constants.RDGAS)

        self._cubed_to_latlon = CubedToLatLon(
            state,
            stencil_factory,
            quantity_factory,
            grid_data,
            grid_type,
            2,
            comm,
        )

        extended_origin = grid_indexing.origin_compute(add=(-1, -1, 0))
        extended_domain = grid_indexing.domain_compute(add=(2, 2, 0))
        origin = grid_indexing.origin_compute()
        domain = grid_indexing.domain_compute()

        self._ua = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])
        self._va = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])
        self._u2f = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])

        self._u2f_factor = stencil_factory.from_origin_domain(
            super_u2f_damping_factor,
            origin=extended_origin,
            domain=extended_domain,
            externals={
                "tau0": self._tau0,
                "rf_cutoff": self._rf_cutoff,
                "ptop": self._ptop,
            },
        )
        self._conserve_heat = stencil_factory.from_origin_domain(
            super_conserve_kinetic_energy_as_heat,
            origin=origin,
            domain=domain,
            externals={
                "rcv": self._rcv,
                "rf_cutoff": self._rf_cutoff,
            },
        )
        self._damp_u = stencil_factory.from_dims_halo(
            super_damp_u,
            compute_dims=[I_DIM, J_INTERFACE_DIM, K_DIM],
            externals={"rf_cutoff": self._rf_cutoff},
        )
        self._damp_v = stencil_factory.from_dims_halo(
            super_damp_v,
            compute_dims=[I_INTERFACE_DIM, J_DIM, K_DIM],
            externals={"rf_cutoff": self._rf_cutoff},
        )
        self._damp_w = stencil_factory.from_dims_halo(
            super_damp_w,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"rf_cutoff": self._rf_cutoff},
        )

    def __call__(
        self,
        u: FloatField,
        v: FloatField,
        w: FloatField,
        pt: FloatField,
        delz: FloatField,
        pfull: FloatFieldK,
        dt: Float,
    ) -> None:
        """
        Args:
            u (inout): D-grid zonal wind
            v (inout): D-grid meridional wind
            w (inout): vertical wind (non-hydrostatic)
            pt (inout): temperature
            delz (inout): unused (Rayleigh_Super does not update delz; kept for a
                common call signature with RayleighFriction)
            pfull (in): reference layer pressure (Fortran pm)
            dt (in): absolute value of the full dynamics timestep (Fortran abs(bdt))
        """
        self._cubed_to_latlon(u, v, self._ua, self._va)
        self._u2f_factor(self._u2f, pfull, Float(dt))
        self._conserve_heat(pt, self._ua, self._va, w, self._u2f, pfull)
        self._damp_u(u, self._u2f, pfull)
        self._damp_v(v, self._u2f, pfull)
        self._damp_w(w, self._u2f, pfull)
