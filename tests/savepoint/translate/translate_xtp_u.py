from f90nml import Namelist

from ndsl import StencilFactory
from ndsl.dsl.gt4py import PARALLEL, computation, interval
from ndsl.dsl.typing import FloatField, FloatFieldIJ
from ndsl.grid import GridData

from pyfv3.stencils import xtp_u
from pyfv3.testing import TranslateDycoreFortranData2Py


def xtp_u_stencil_defn(
    ub_contra_times_dt: FloatField,
    u: FloatField,
    updated_u: FloatField,
    dx: FloatFieldIJ,
    dxa: FloatFieldIJ,
    rdx: FloatFieldIJ,
):
    with computation(PARALLEL), interval(...):
        updated_u = xtp_u.advect_u_along_x(u, ub_contra_times_dt, rdx, dx, dxa, 1.0)


class XTP_U:
    def __init__(
        self,
        stencil_factory: StencilFactory,
        grid_data: GridData,
        grid_type: int,
        iord: int,
    ):
        if iord not in (5, 6, 7, 8):
            raise NotImplementedError(
                f"Currently xtp_v is only supported for hord_mt == 5,6,7,8 - got {iord}."
            )
        assert (grid_type < 3) or (grid_type == 4)
        grid_indexing = stencil_factory.grid_indexing

        origin = grid_indexing.origin_compute()
        domain = grid_indexing.domain_compute(add=(1, 1, 0))
        self._dx = grid_data.dx
        self._dxa = grid_data.dxa
        self._rdx = grid_data.rdx
        ax_offsets = grid_indexing.axis_offsets(origin, domain)
        self._stencil = stencil_factory.from_origin_domain(
            xtp_u_stencil_defn,
            externals={
                "iord": iord,
                "mord": iord,
                "xt_minmax": False,
                "grid_type": grid_type,
                **ax_offsets,
            },
            origin=origin,
            domain=domain,
        )

    def __call__(self, c: FloatField, u: FloatField, flux: FloatField):
        """
        Compute flux of kinetic energy in x-dir.

        Args:
            c (in): product of x-dir wind on cell corners and timestep
            u (in): x-dir wind on D-grid
            flux (out): Flux of kinetic energy
        """
        self._stencil(c, u, flux, self._dx, self._dxa, self._rdx)


class TranslateXTP_U(TranslateDycoreFortranData2Py):
    def __init__(
        self,
        grid,
        namelist: Namelist,
        stencil_factory: StencilFactory,
    ):
        super().__init__(grid, namelist, stencil_factory)
        c_info = self.grid.compute_dict_buffer_2d()
        c_info["serialname"] = "ub"
        flux_info = self.grid.compute_dict_buffer_2d()
        flux_info["serialname"] = "vb"
        self.in_vars["data_vars"] = {"c": c_info, "u": {}, "flux": flux_info}
        self.in_vars["parameters"] = []
        self.out_vars = {"flux": flux_info}

    def compute_from_storage(self, inputs):
        xtp_obj = XTP_U(
            stencil_factory=self.stencil_factory,
            grid_data=self.grid.grid_data,
            grid_type=self.config.grid_type,
            iord=self.config.hord_mt,
        )
        xtp_obj(inputs["c"], inputs["u"], inputs["flux"])
        return inputs
