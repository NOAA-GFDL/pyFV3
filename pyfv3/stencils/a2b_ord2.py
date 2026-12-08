from ndsl import GridIndexing, NDSLRuntime, QuantityFactory, StencilFactory
from ndsl.constants import I_INTERFACE_DIM, J_INTERFACE_DIM, K_DIM
from ndsl.dsl.gt4py import PARALLEL, computation, interval
from ndsl.dsl.typing import Float, FloatField, FloatFieldI64, FloatFieldIJ64
from ndsl.grid import GridData

r3 = Float(1.0 / 3.0)


def a2b_ord2_interior(qin: FloatField, qout: FloatField):
    """
    4-point average interpolation from cell centers to cell corners.
    """
    with computation(PARALLEL), interval(...):
        qout = 0.25 * (qin[-1, -1, 0] + qin[0, -1, 0] + qin[-1, 0, 0] + qin)


def a2b_ord2_sw_corner(qin: FloatField, qout: FloatField):
    with computation(PARALLEL), interval(...):
        qout = r3 * (qin + qin[0, -1, 0] + qin[-1, 0, 0])


def a2b_ord2_se_corner(qin: FloatField, qout: FloatField):
    with computation(PARALLEL), interval(...):
        qout = r3 * (qin + qin[-1, 0, 0] + qin[-1, -1, 0])


def a2b_ord2_ne_corner(qin: FloatField, qout: FloatField):
    with computation(PARALLEL), interval(...):
        qout = r3 * (qin[-1, -1, 0] + qin[0, -1, 0] + qin[-1, 0, 0])


def a2b_ord2_nw_corner(qin: FloatField, qout: FloatField):
    with computation(PARALLEL), interval(...):
        qout = r3 * (qin + qin[0, -1, 0] + qin[-1, -1, 0])


def qout_x_edge(qin: FloatField, edge_w: FloatFieldIJ64, qout: FloatField):
    """
    West/East tile-edge columns.
    """
    with computation(PARALLEL), interval(...):
        q2 = 0.5 * (qin[-1, 0, 0] + qin)
        qout = edge_w * q2[0, -1, 0] + (1.0 - edge_w) * q2


def qout_y_edge(qin: FloatField, edge_s: FloatFieldI64, qout: FloatField):
    """
    South/North tile-edge rows.
    """
    with computation(PARALLEL), interval(...):
        q1 = 0.5 * (qin[0, -1, 0] + qin)
        qout = edge_s * q1[-1, 0, 0] + (1.0 - edge_s) * q1


def doubly_periodic_a2b_ord2_stencil(qout: FloatField, qin: FloatField):
    with computation(PARALLEL), interval(...):
        qout = 0.25 * (qin[-1, -1, 0] + qin[0, -1, 0] + qin[-1, 0, 0] + qin)


class AGrid2BGridSecondOrder(NDSLRuntime):
    """
    `qout` is `qin` moved from the A grid to the B grid.

    Fortran name is a2b_ord2, test module is A2B_Ord2.
    """

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        grid_data: GridData,
        grid_type: int,
        z_dim=K_DIM,
    ):
        """
        Args:
            stencil_factory: creates stencils
            quantity_factory: to create tmp quantities
            grid_data: used for the interpolation
            grid_type: integer representing the type of grid
            z_dim: defines whether vertical dimension is centered or staggered
        """
        super().__init__(stencil_factory)

        if grid_type not in (0, 4):
            raise RuntimeError(
                "A-Grid to B-Grid 2nd order (a2b_ord2):"
                f" grid type {grid_type} is not implemented. 0 and 4 available."
            )
        self._idx: GridIndexing = stencil_factory.grid_indexing
        self.grid_type = grid_type

        if grid_type < 3:
            self._edge_w = grid_data.edge_w
            self._edge_e = grid_data.edge_e
            self._edge_s = grid_data.edge_s
            self._edge_n = grid_data.edge_n

            _, (z_domain,) = self._idx.get_origin_domain([z_dim])
            corner_domain = (1, 1, z_domain)

            self._sw_corner_stencil = stencil_factory.from_origin_domain(
                a2b_ord2_sw_corner,
                origin=self._idx.origin_compute(),
                domain=corner_domain,
            )
            self._se_corner_stencil = stencil_factory.from_origin_domain(
                a2b_ord2_se_corner,
                origin=(self._idx.iec + 1, self._idx.jsc, self._idx.origin[2]),
                domain=corner_domain,
            )
            self._ne_corner_stencil = stencil_factory.from_origin_domain(
                a2b_ord2_ne_corner,
                origin=(self._idx.iec + 1, self._idx.jec + 1, self._idx.origin[2]),
                domain=corner_domain,
            )
            self._nw_corner_stencil = stencil_factory.from_origin_domain(
                a2b_ord2_nw_corner,
                origin=(self._idx.isc, self._idx.jec + 1, self._idx.origin[2]),
                domain=corner_domain,
            )

            js2 = self._idx.jsc + 1 if self._idx.south_edge else self._idx.jsc
            je1 = self._idx.jec if self._idx.north_edge else self._idx.jec + 1
            dj2 = je1 - js2 + 1

            # edge_w is singleton in the I-dimension to work around gt4py not yet
            # supporting J-fields. As a result, the origin has to be zero for
            # edge_w, anything higher is outside its index range
            self._qout_x_edge_west = stencil_factory.from_origin_domain(
                qout_x_edge,
                origin={
                    "_all_": (self._idx.isc, js2, self._idx.origin[2]),
                    "edge_w": (0, js2),
                },
                domain=(1, dj2, z_domain),
            )
            self._qout_x_edge_east = stencil_factory.from_origin_domain(
                qout_x_edge,
                origin={
                    "_all_": (self._idx.iec + 1, js2, self._idx.origin[2]),
                    "edge_w": (0, js2),
                },
                domain=(1, dj2, z_domain),
            )

            is2 = self._idx.isc + 1 if self._idx.west_edge else self._idx.isc
            ie1 = self._idx.iec if self._idx.east_edge else self._idx.iec + 1
            di2 = ie1 - is2 + 1
            self._qout_y_edge_south = stencil_factory.from_origin_domain(
                qout_y_edge,
                origin=(is2, self._idx.jsc, self._idx.origin[2]),
                domain=(di2, 1, z_domain),
            )
            self._qout_y_edge_north = stencil_factory.from_origin_domain(
                qout_y_edge,
                origin=(is2, self._idx.jec + 1, self._idx.origin[2]),
                domain=(di2, 1, z_domain),
            )

            origin, domain = self._idx.get_origin_domain(
                dims=(I_INTERFACE_DIM, J_INTERFACE_DIM, z_dim),
            )
            origin, domain = self._exclude_tile_edges(origin, domain)

            self._interior_stencil = stencil_factory.from_origin_domain(
                a2b_ord2_interior, origin=origin, domain=domain
            )
        else:  # grid type >= 3:
            self._doubly_periodic_a2b_ord2 = stencil_factory.from_dims_halo(
                doubly_periodic_a2b_ord2_stencil,
                compute_dims=[I_INTERFACE_DIM, J_INTERFACE_DIM, z_dim],
            )

    def _exclude_tile_edges(self, origin, domain, dims=("x", "y")):
        """
        Args:
            origin: origin for which to exclude tile edges
            domain: domain for which to exclude tile edges
            dims: dimensions on which to exclude tile edges,
                can include "x" or "y" and defaults to both
        """
        origin, domain = list(origin), list(domain)
        # don't compute last point in tile domain on each edge
        if self._idx.south_edge and "y" in dims:
            origin[1] += 1
            domain[1] -= 1  # must adjust domain to keep endpoint the same
        if self._idx.north_edge and "y" in dims:
            domain[1] -= 1
        if self._idx.west_edge and "x" in dims:
            origin[0] += 1
            domain[0] -= 1
        if self._idx.east_edge and "x" in dims:
            domain[0] -= 1
        return tuple(origin), tuple(domain)

    def __call__(self, qin: FloatField, qout: FloatField):
        """
        Converts qin from A-grid to B-grid in qout.

        Args:
            qin (in): Input on A-grid
            qout (out): Output on B-grid
        """

        if self.grid_type < 3:
            self._sw_corner_stencil(qin, qout)
            self._se_corner_stencil(qin, qout)
            self._ne_corner_stencil(qin, qout)
            self._nw_corner_stencil(qin, qout)

            if self._idx.west_edge:
                self._qout_x_edge_west(qin, self._edge_w, qout)
            if self._idx.east_edge:
                self._qout_x_edge_east(qin, self._edge_e, qout)

            if self._idx.south_edge:
                self._qout_y_edge_south(qin, self._edge_s, qout)
            if self._idx.north_edge:
                self._qout_y_edge_north(qin, self._edge_n, qout)

            self._interior_stencil(qin, qout)
        else:  # grid type >= 3:
            self._doubly_periodic_a2b_ord2(qout, qin)
