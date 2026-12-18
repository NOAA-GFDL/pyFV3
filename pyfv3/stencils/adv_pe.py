from ndsl import NDSLRuntime, Quantity, QuantityFactory, StencilFactory
from ndsl.constants import I_DIM, I_INTERFACE_DIM, J_DIM, J_INTERFACE_DIM, K_DIM
from ndsl.dsl.gt4py import PARALLEL, computation
from ndsl.dsl.gt4py import function as gtfunction
from ndsl.dsl.gt4py import interval
from ndsl.dsl.typing import (
    Float32,
    FloatField,
    FloatFieldIJ,
    FloatFieldIJ64,
)
from ndsl.grid import GridData

from pyfv3.stencils.a2b_ord2 import AGrid2BGridSecondOrder


def _cartesian_component(quantity: Quantity, component: int) -> Quantity:
    """
    Extract one 2D component of a [*, *, 3] cartesian metric Quantity.

    Mirrors GridData._fC_from_data:
        builds a new Quantity sharing the horizontal metadata of the source field.
    """
    data = quantity.np.ascontiguousarray(quantity[:, :, component])
    return Quantity(
        data,
        dims=quantity.dims[:-1],
        units=quantity.units,
        origin=quantity.origin[:-1],
        extent=quantity.extent[:-1],
        backend=quantity.backend,
        allow_mismatch_float_precision=True,
        number_of_halo_points=quantity.metadata.n_halo,
    )


@gtfunction
def vect_wind(up, vp, ec1, ec2):
    return up * ec1 + vp * ec2


def wind_vectors_cubed(
    ua: FloatField,
    va: FloatField,
    ec1_x: FloatFieldIJ64,
    ec1_y: FloatFieldIJ64,
    ec1_z: FloatFieldIJ64,
    ec2_x: FloatFieldIJ64,
    ec2_y: FloatFieldIJ64,
    ec2_z: FloatFieldIJ64,
    v3_x: FloatField,
    v3_y: FloatField,
    v3_z: FloatField,
):
    """
    3D Cartesian wind vector at cell centers, from the layer-averaged A-grid winds.
    """
    with computation(PARALLEL):
        with interval(0, -1):
            up = 0.5 * (ua + ua[0, 0, 1])
            vp = 0.5 * (va + va[0, 0, 1])
            v3_x = vect_wind(up, vp, ec1_x, ec2_x)
            v3_y = vect_wind(up, vp, ec1_y, ec2_y)
            v3_z = vect_wind(up, vp, ec1_z, ec2_z)
        with interval(-1, None):
            v3_x = vect_wind(ua, va, ec1_x, ec2_x)
            v3_y = vect_wind(ua, va, ec1_y, ec2_y)
            v3_z = vect_wind(ua, va, ec1_z, ec2_z)


def pin_from_pem(pem: FloatField, pin: FloatField):
    """
    Interface pressure at level k+1.
    """
    with computation(PARALLEL), interval(...):
        pin = pem[0, 0, 1]


# For reference
# Dev NOTE: we cannot move pdx,pdy to f32 from within a gt.function
# @gtfunction
# def green_grad(pb, dx, dy, en1, en2):
#     """
#     Gradient of a corner-interpolated field by Green's theorem.
#     """
#     pdx = (pb + pb[1, 0, 0]) * dx * en1
#     pdy = (pb + pb[0, 1, 0]) * dy * en2
#     return pdx[0, 1, 0] - pdx - pdy + pdy[1, 0, 0]


@gtfunction
def green_grad_pdx(pb, dx, en1):
    return (pb + pb[1, 0, 0]) * dx * en1


@gtfunction
def green_grad_pdy(pb, dy, en2):
    return (pb + pb[0, 1, 0]) * dy * en2


def adv_pe_update(
    omga: FloatField,
    pb: FloatField,
    v3_x: FloatField,
    v3_y: FloatField,
    v3_z: FloatField,
    dx: FloatFieldIJ,
    dy: FloatFieldIJ,
    en1_x: FloatFieldIJ64,
    en1_y: FloatFieldIJ64,
    en1_z: FloatFieldIJ64,
    en2_x: FloatFieldIJ64,
    en2_y: FloatFieldIJ64,
    en2_z: FloatFieldIJ64,
    rarea: FloatFieldIJ,
):
    """
    Advective term of the omega equation.
    """
    # Green gradient per cartesian axis
    with computation(PARALLEL), interval(...):
        pdx: Float32 = green_grad_pdx(pb, dx, en1_x)
        pdy: Float32 = green_grad_pdy(pb, dy, en2_x)

    with computation(PARALLEL), interval(...):
        grad_x = pdx[0, 1, 0] - pdx - pdy + pdy[1, 0, 0]

    with computation(PARALLEL), interval(...):
        pdx: Float32 = green_grad_pdx(pb, dx, en1_y)  # type: ignore[no-redef]
        pdy: Float32 = green_grad_pdy(pb, dy, en2_y)  # type: ignore[no-redef]

    with computation(PARALLEL), interval(...):
        grad_y = pdx[0, 1, 0] - pdx - pdy + pdy[1, 0, 0]

    with computation(PARALLEL), interval(...):
        pdx: Float32 = green_grad_pdx(pb, dx, en1_z)  # type: ignore[no-redef]
        pdy: Float32 = green_grad_pdy(pb, dy, en2_z)  # type: ignore[no-redef]

    with computation(PARALLEL), interval(...):
        grad_z = pdx[0, 1, 0] - pdx - pdy + pdy[1, 0, 0]

    # Update Omega
    with computation(PARALLEL), interval(...):
        omga = omga + 0.5 * rarea * (v3_x * grad_x + v3_y * grad_y + v3_z * grad_z)


class AdvectivePressureForOmega(NDSLRuntime):
    """
    Advective term for the "old omega" computation.

    Fortran name is adv_pe (dyn_core.F90).

    Requires the cartesian metric vectors on GridData:
        ec1, ec2: [I_DIM, J_DIM, 3] unit vectors at cell centers
        en1: [I_DIM, J_INTERFACE_DIM, 3] J-edge unit vectors
        en2: [I_INTERFACE_DIM, J_DIM, 3] I-edge unit vectors
    """

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        grid_data: GridData,
        grid_type: int,
    ):
        super().__init__(stencil_factory)

        self._a2b_ord2 = AGrid2BGridSecondOrder(
            stencil_factory, quantity_factory, grid_data, grid_type
        )

        self._ec1 = [_cartesian_component(grid_data.ec1, n) for n in range(3)]
        self._ec2 = [_cartesian_component(grid_data.ec2, n) for n in range(3)]
        self._en1 = [_cartesian_component(grid_data.en1, n) for n in range(3)]
        self._en2 = [_cartesian_component(grid_data.en2, n) for n in range(3)]

        self._dx = grid_data.dx
        self._dy = grid_data.dy
        self._rarea = grid_data.rarea

        self._v3_x = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])
        self._v3_y = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])
        self._v3_z = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])
        self._pin = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])
        self._pb = self.make_local(
            quantity_factory, [I_INTERFACE_DIM, J_INTERFACE_DIM, K_DIM]
        )

        self._wind_vectors = stencil_factory.from_dims_halo(
            wind_vectors_cubed,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._pin_stencil = stencil_factory.from_dims_halo(
            pin_from_pem,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            compute_halos=(1, 1, 0),
        )
        self._update = stencil_factory.from_dims_halo(
            adv_pe_update,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

    def __call__(
        self,
        ua: FloatField,
        va: FloatField,
        pem: FloatField,
        om: FloatField,
    ):
        """
        Args:
            ua (in): A-grid x-wind
            va (in): A-grid y-wind
            pem (in): interface pressure, defined with 1 halo point
            om (inout): omega, updated in place with the advective term
        """
        self._wind_vectors(
            ua,
            va,
            self._ec1[0],
            self._ec1[1],
            self._ec1[2],
            self._ec2[0],
            self._ec2[1],
            self._ec2[2],
            self._v3_x,
            self._v3_y,
            self._v3_z,
        )
        self._pin_stencil(pem, self._pin)
        self._a2b_ord2(self._pin, self._pb)
        self._update(
            om,
            self._pb,
            self._v3_x,
            self._v3_y,
            self._v3_z,
            self._dx,
            self._dy,
            self._en1[0],
            self._en1[1],
            self._en1[2],
            self._en2[0],
            self._en2[1],
            self._en2[2],
            self._rarea,
        )
