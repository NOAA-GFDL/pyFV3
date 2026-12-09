import numpy as np

from ndsl import NDSLRuntime, Quantity, QuantityFactory, StencilFactory
from ndsl.constants import I_DIM, I_INTERFACE_DIM, J_DIM, J_INTERFACE_DIM, K_DIM
from ndsl.dsl.gt4py import PARALLEL, computation
from ndsl.dsl.gt4py import function as gtfunction
from ndsl.dsl.gt4py import interval
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ, FloatFieldIJ64
from ndsl.grid import GridData, MetricTerms
from ndsl.grid.gnomonic import lon_lat_to_xyz, normalize_xyz, xyz_midpoint
from pyfv3.stencils.a2b_ord2 import AGrid2BGridSecondOrder


def _cartesian_metrics(
    quantity_factory: QuantityFactory,
    grid_data: GridData,
    metric_terms: MetricTerms | None,
):
    """
    Unit vectors needed by the old-omega advective term (Fortran gridstruct%ec1,
    ec2, en1, en2), built the way fv_grid_utils does it: from the corner
    coordinates in 64-bit (R_GRID) precision.

    Only the compute domain is meaningful, halo values are not used by adv_pe.

    Returns four lists (ec1, ec2, en1, en2) of three float64 Quantities
    (x, y, z components), on [I, J], [I, J], [I, J+1] and [I+1, J] respectively.
    """
    np_module = grid_data.lon.np
    if metric_terms is not None:
        # 64-bit corner lon/lat, as in the Fortran (R_GRID)
        lon = metric_terms._grid_64[:, :, 0]
        lat = metric_terms._grid_64[:, :, 1]
    else:
        lon = grid_data.lon[:]
        lat = grid_data.lat[:]
    xyz = lon_lat_to_xyz(
        np_module.asarray(lon, dtype=np.float64),
        np_module.asarray(lat, dtype=np.float64),
        np_module,
    )
    cross = np_module.cross

    # Halo corners have coincident points, which normalize to NaN: not used.
    with np.errstate(invalid="ignore", divide="ignore"):
        return _unit_vectors(quantity_factory, xyz, cross)


def _unit_vectors(quantity_factory: QuantityFactory, xyz, cross):
    # ec1, ec2: cell-center unit vectors (Fortran get_center_vect)
    center = xyz_midpoint(xyz[:-1, :-1], xyz[1:, :-1], xyz[:-1, 1:], xyz[1:, 1:])
    p3 = cross(
        xyz_midpoint(xyz[1:, :-1], xyz[1:, 1:]),
        xyz_midpoint(xyz[:-1, :-1], xyz[:-1, 1:]),
    )
    ec1 = normalize_xyz(cross(center, p3))
    p3 = cross(
        xyz_midpoint(xyz[:-1, 1:], xyz[1:, 1:]),
        xyz_midpoint(xyz[:-1, :-1], xyz[1:, :-1]),
    )
    ec2 = normalize_xyz(cross(center, p3))

    # en1, en2: edge unit normals (Fortran en1/en2 in fv_grid_utils)
    en1 = normalize_xyz(cross(xyz[:-1, :], xyz[1:, :]))
    en2 = normalize_xyz(cross(xyz[:, 1:], xyz[:, :-1]))

    def to_quantities(array, dims):
        components = []
        for n in range(3):
            quantity = quantity_factory.zeros(
                dims,
                "",
                dtype=np.float64,
                allow_mismatch_float_precision=True,
            )
            ni, nj = array.shape[:2]
            quantity[:ni, :nj] = array[:, :, n]
            components.append(quantity)
        return components

    return (
        to_quantities(ec1, [I_DIM, J_DIM]),
        to_quantities(ec2, [I_DIM, J_DIM]),
        to_quantities(en1, [I_DIM, J_INTERFACE_DIM]),
        to_quantities(en2, [I_INTERFACE_DIM, J_DIM]),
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
    with computation(PARALLEL), interval(...):
        pdx_x: Float = (pb + pb[1, 0, 0]) * dx * en1_x
        pdx_y: Float = (pb + pb[1, 0, 0]) * dx * en1_y
        pdx_z: Float = (pb + pb[1, 0, 0]) * dx * en1_z
        pdy_x: Float = (pb + pb[0, 1, 0]) * dy * en2_x
        pdy_y: Float = (pb + pb[0, 1, 0]) * dy * en2_y
        pdy_z: Float = (pb + pb[0, 1, 0]) * dy * en2_z
        grad_x = pdx_x[0, 1, 0] - pdx_x - pdy_x + pdy_x[1, 0, 0]
        grad_y = pdx_y[0, 1, 0] - pdx_y - pdy_y + pdy_y[1, 0, 0]
        grad_z = pdx_z[0, 1, 0] - pdx_z - pdy_z + pdy_z[1, 0, 0]
        omga = omga + 0.5 * rarea * (v3_x * grad_x + v3_y * grad_y + v3_z * grad_z)


class AdvectivePressureForOmega(NDSLRuntime):
    """
    Advective term for the "old omega" computation.

    Fortran name is adv_pe (dyn_core.F90).

    NDSL's GridData does not provide the cartesian unit vectors this needs
    (ec1, ec2 at cell centers, en1/en2 edge normals), so they are built here from
    the corner longitudes/latitudes. Pass `metric_terms` to use the 64-bit grid,
    as the Fortran does; otherwise the (model precision) GridData lon/lat is used.
    """

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        grid_data: GridData,
        grid_type: int,
        metric_terms: MetricTerms | None = None,
    ):
        super().__init__(stencil_factory)

        if grid_type >= 3:
            raise NotImplementedError(
                "adv_pe: the edge normals (en1, en2) are not defined by the Fortran"
                f" for grid_type {grid_type}, only grid_type < 3 is supported."
            )

        self._a2b_ord2 = AGrid2BGridSecondOrder(
            stencil_factory, quantity_factory, grid_data, grid_type
        )

        self._ec1, self._ec2, self._en1, self._en2 = _cartesian_metrics(
            quantity_factory, grid_data, metric_terms
        )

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
