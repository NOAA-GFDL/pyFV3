from gt4py.cartesian.gtscript import __INLINED, PARALLEL, computation, interval

from ndsl import StencilFactory
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.typing import FloatField, FloatFieldIJ
from ndsl.grid import GridData


def c2l_ord2_stencil(
    u: FloatField,
    v: FloatField,
    dx: FloatFieldIJ,
    dy: FloatFieldIJ,
    a11: FloatFieldIJ,
    a12: FloatFieldIJ,
    a21: FloatFieldIJ,
    a22: FloatFieldIJ,
    ua: FloatField,
    va: FloatField,
):
    """
    Args:
        u (in): x-wind on D-grid
        v (in): y-wind on D-grid
        dx (in)
        dy (in)
        a11 (in)
        a12 (in)
        a21 (in)
        a22 (in)
        ua (out): x-wind on A-grid
        va (out): y-wind on A-grid
    """
    from __externals__ import grid_type

    with computation(PARALLEL), interval(...):
        if __INLINED(grid_type < 4):
            wu = u * dx
            wv = v * dy
            # Co-variant vorticity-conserving interpolation
            u1 = 2.0 * (wu + wu[0, 1, 0]) / (dx + dx[0, 1])
            v1 = 2.0 * (wv + wv[1, 0, 0]) / (dy + dy[1, 0])
            # Cubed (cell center co-variant winds) to lat-lon
            ua = a11 * u1 + a12 * v1
            va = a21 * u1 + a22 * v1
        else:
            ua = 0.5 * (u + u[0, 1, 0])
            va = 0.5 * (v + v[1, 0, 0])


class CubedToLatLonOrd2:
    """
    Second order D-grid to A-grid wind interpolation.

    Fortran name is c2l_ord2 (fv_grid_utils.F90).

    NDSL's CubedToLatLon(order=2) cannot currently be built, its stencil is wrapped
    by `mark_untested`, which hides the stencil arguments. This is the same stencil
    without the wrapper. No halo exchange is needed at second order.
    """

    def __init__(
        self,
        stencil_factory: StencilFactory,
        grid_data: GridData,
        grid_type: int,
    ):
        self._dx = grid_data.dx
        self._dy = grid_data.dy
        self._a11 = grid_data.a11
        self._a12 = grid_data.a12
        self._a21 = grid_data.a21
        self._a22 = grid_data.a22
        self._compute_cubed_to_latlon = stencil_factory.from_dims_halo(
            func=c2l_ord2_stencil,
            externals={"grid_type": grid_type},
            compute_dims=[I_DIM, J_DIM, K_DIM],
            compute_halos=(1, 1),
        )

    def __call__(
        self,
        u: FloatField,
        v: FloatField,
        ua: FloatField,
        va: FloatField,
    ) -> None:
        """
        Args:
            u (in): x-wind on D-grid
            v (in): y-wind on D-grid
            ua (out): x-wind on A-grid
            va (out): y-wind on A-grid
        """
        self._compute_cubed_to_latlon(
            u,
            v,
            self._dx,
            self._dy,
            self._a11,
            self._a12,
            self._a21,
            self._a22,
            ua,
            va,
        )
