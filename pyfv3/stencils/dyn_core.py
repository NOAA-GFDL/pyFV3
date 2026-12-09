from collections.abc import Mapping

import dace
import numpy as np

import ndsl.constants as constants
import pyfv3.stencils.adv_pe as adv_pe
import pyfv3.stencils.d_sw as d_sw
import pyfv3.stencils.nh_p_grad as nh_p_grad
import pyfv3.stencils.pe_halo as pe_halo
import pyfv3.stencils.ray_fast as ray_fast
import pyfv3.stencils.temperature_adjust as temperature_adjust
import pyfv3.stencils.updatedzc as updatedzc
import pyfv3.stencils.updatedzd as updatedzd
from ndsl import (
    GridIndexing,
    NDSLRuntime,
    Quantity,
    QuantityFactory,
    StencilFactory,
    WrappedHaloUpdater,
)
from ndsl.constants import (
    I_DIM,
    I_INTERFACE_DIM,
    J_DIM,
    J_INTERFACE_DIM,
    K_DIM,
    K_INTERFACE_DIM,
)
from ndsl.dsl.gt4py import (
    __INLINED,
    BACKWARD,
    FORWARD,
    PARALLEL,
    computation,
    interval,
)
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ
from ndsl.grid import DampingCoefficients, GridData, MetricTerms
from ndsl.stencils import copy
from ndsl.typing import Communicator
from pyfv3._config import AcousticDynamicsConfig
from pyfv3.dycore_state import DycoreState
from pyfv3.stencils.c_sw import CGridShallowWaterDynamics
from pyfv3.stencils.del2cubed import HyperdiffusionDamping
from pyfv3.stencils.pk3_halo import PK3Halo
from pyfv3.stencils.riem_solver3 import NonhydrostaticVerticalSolver
from pyfv3.stencils.riem_solver_c import NonhydrostaticVerticalSolverCGrid

if Float == np.float32:
    HUGE_R = Float(1.0e8)
else:
    HUGE_R = Float(1.0e40)


def gz_from_surface_height_and_thicknesses(
    zs: FloatFieldIJ, delz: FloatField, gz: FloatField
):
    """
    Args:
        zs (in): surface height
        delz (in): layer thickness
        gz (out): geopotential height
    """
    with computation(BACKWARD):
        with interval(-1, None):
            gz[0, 0, 0] = zs
        with interval(0, -1):
            gz[0, 0, 0] = gz[0, 0, 1] - delz


def interface_pressure_from_toa_pressure_and_thickness(
    delp: FloatField, pem: FloatField, ptop: Float
):
    """
    Args:
        delp (in): pressure thickness of atmospheric layer
        pem (out): interface pressure
        ptop (in): pressure at top of atmosphere
    """
    with computation(FORWARD):
        with interval(0, 1):
            pem[0, 0, 0] = ptop
        with interval(1, None):
            pem[0, 0, 0] = pem[0, 0, -1] + delp[0, 0, -1]


def omega_from_pe_pem(pe: FloatField, pem: FloatField, omga: FloatField, rdt: Float):
    """
    Omega from the change in interface pressure over the last acoustic substep.

    Args:
        pe (in): interface pressure
        pem (in): interface pressure at the start of the acoustic substep
        omga (out): vertical pressure velocity
        rdt (in): 1 / acoustic timestep
    """
    with computation(PARALLEL), interval(...):
        omga = (pe[0, 0, 1] - pem[0, 0, 1]) * rdt


def omega_from_mass_convergence(
    omga: FloatField,
    xfx: FloatField,
    yfx: FloatField,
    rarea: FloatFieldIJ,
    rdt: Float,
):
    """
    Omega from the D-grid mass flux divergence (non use_old_omega path).

    Args:
        omga (inout): holds delp on entry, overwritten with omega
        xfx (in): flux of area in x-direction
        yfx (in): flux of area in y-direction
        rarea (in): 1 / gridcell area
        rdt (in): 1 / acoustic timestep
    """
    with computation(PARALLEL), interval(...):
        omga = omga * (xfx - xfx[1, 0, 0] + yfx - yfx[0, 1, 0]) * rarea * rdt


def cumulative_omega_sum(omga: FloatField, om2d: FloatField):
    """
    Vertical cumulative sum turning layer mass convergence into
    pressure velocity (non use_old_omega path).

    Args:
        omga (inout): layer omega on entry, cumulative sum on exit
        om2d (out): temporary
    """
    with computation(FORWARD):
        with interval(0, 1):
            om2d = omga
        with interval(1, None):
            om2d = om2d[0, 0, -1] + omga
            omga = om2d


def compute_geopotential(zh: FloatField, gz: FloatField):
    with computation(PARALLEL), interval(...):
        gz = zh * constants.GRAV


def p_grad_c_stencil_x(
    rdxc: FloatFieldIJ,
    uc: FloatField,
    delpc: FloatField,
    pkc: FloatField,
    gz: FloatField,
    dt2: Float,
):
    """
    Update C-grid winds from the backwards-in-time pressure gradient force

    When this is run the C-grid winds have almost been completely
    updated by computing the momentum equation terms, but the pressure
    gradient force term has not yet been applied. This stencil completes
    the equation and Arakawa C-grid winds have been advected half a timestep
    upon completing this stencil.

    Args:
        rdxc (in):
        uc (inout): x-velocity on the C-grid, has been updated due to advection
            but not yet due to pressure gradient force
        delpc (in): vertical delta in pressure
        pkc (in): pressure if non-hydrostatic,
            (edge pressure)**(moist kappa) if hydrostatic
        gz (in):  height of the model grid cells (m)
        dt2 (in): half a model timestep (for C-grid update) in seconds
    """
    from __externals__ import hydrostatic

    # derivation in Lin 1997 https://doi.org/10.1002/qj.49712354214
    # FV3 documentation Section 6.6

    with computation(PARALLEL), interval(...):
        if __INLINED(hydrostatic):
            wk = pkc[0, 0, 1] - pkc
        else:
            wk = delpc
        # wk is pressure gradient
        uc = uc + dt2 * rdxc / (wk[-1, 0, 0] + wk) * (
            (gz[-1, 0, 1] - gz) * (pkc[0, 0, 1] - pkc[-1, 0, 0])
            + (gz[-1, 0, 0] - gz[0, 0, 1]) * (pkc[-1, 0, 1] - pkc)
        )


def p_grad_c_stencil_y(
    rdyc: FloatFieldIJ,
    vc: FloatField,
    delpc: FloatField,
    pkc: FloatField,
    gz: FloatField,
    dt2: Float,
):
    """
    See p_grad_c_stencil_y
    """
    from __externals__ import hydrostatic

    with computation(PARALLEL), interval(...):
        if __INLINED(hydrostatic):
            wk = pkc[0, 0, 1] - pkc
        else:
            wk = delpc
        # wk is pressure gradient
        vc = vc + dt2 * rdyc / (wk[0, -1, 0] + wk) * (
            (gz[0, -1, 1] - gz) * (pkc[0, 0, 1] - pkc[0, -1, 0])
            + (gz[0, -1, 0] - gz[0, 0, 1]) * (pkc[0, -1, 1] - pkc)
        )


def get_nk_heat_dissipation(
    config: d_sw.DGridShallowWaterLagrangianDynamicsConfig, npz: int
) -> int:
    # determines whether to convert dissipated kinetic energy into heat in the full
    # column, not at all, or in 1 or 2 of the top of atmosphere sponge layers
    if config.convert_ke or config.vtdm4 > 1.0e-4:
        nk_heat_dissipation = npz
    else:
        if config.d2_bg_k1 < 1.0e-3:
            nk_heat_dissipation = 0
        else:
            if config.d2_bg_k2 < 1.0e-3:
                nk_heat_dissipation = 1
            else:
                nk_heat_dissipation = 2
    return nk_heat_dissipation


# TODO unused function (forgot to remove when moving to locals?)
def dyncore_temporaries(
    quantity_factory: QuantityFactory,
) -> Mapping[str, Quantity]:
    temporaries: dict[str, Quantity] = {}
    for name in [
        "ut",
        "vt",
        "pem",
        "pk3",
        "heat_source",
        "cappa",
        "dpx",
    ]:
        # TODO: the dimensions of ut and vt may not be correct,
        #       because they are not used. double-check and correct as needed.
        temporaries[name] = quantity_factory.zeros(
            dims=[I_DIM, J_DIM, K_DIM],
            units="unknown",
            dtype=Float,
        )
    for name in ["gz", "pkc", "zh"]:
        temporaries[name] = quantity_factory.zeros(
            dims=[I_DIM, J_DIM, K_INTERFACE_DIM],
            units="unknown",
            dtype=Float,
        )
    temporaries["divgd"] = quantity_factory.zeros(
        dims=[I_INTERFACE_DIM, J_INTERFACE_DIM, K_DIM],
        units="unknown",
        dtype=Float,
    )
    temporaries["ws3"] = quantity_factory.zeros(
        dims=[I_DIM, J_DIM],
        units="unknown",
        dtype=Float,
    )
    for name in ["crx", "xfx"]:
        temporaries[name] = quantity_factory.zeros(
            dims=[I_INTERFACE_DIM, J_DIM, K_DIM],
            units="unknown",
            dtype=Float,
        )
    for name in ["cry", "yfx"]:
        temporaries[name] = quantity_factory.zeros(
            dims=[I_DIM, J_INTERFACE_DIM, K_DIM],
            units="unknown",
            dtype=Float,
        )
    return temporaries


class AcousticDynamics(NDSLRuntime):
    """
    Fortran name is dyn_core
    Performs the Lagrangian acoustic dynamics described by Lin 2004
    """

    class _HaloUpdaters(object):
        """Encapsulate all HaloUpdater objects"""

        def __init__(
            self,
            comm: Communicator,
            grid_indexing: GridIndexing,
            quantity_factory: QuantityFactory,
            state: DycoreState,
            cappa: Quantity,
            gz: Quantity,
            zh: Quantity,
            divgd: Quantity,
            heat_source: Quantity,
            pkc: Quantity,
        ):
            # Define the memory specification required
            # Those can be re-used as they are read-only descriptors
            full_size_xyz_halo_spec = quantity_factory.get_quantity_halo_spec(
                dims=[I_DIM, J_DIM, K_DIM],
                n_halo=grid_indexing.n_halo,
                dtype=Float,
            )
            full_size_xyiz_halo_spec = quantity_factory.get_quantity_halo_spec(
                dims=[I_DIM, J_INTERFACE_DIM, K_DIM],
                n_halo=grid_indexing.n_halo,
                dtype=Float,
            )
            full_size_xiyz_halo_spec = quantity_factory.get_quantity_halo_spec(
                dims=[I_INTERFACE_DIM, J_DIM, K_DIM],
                n_halo=grid_indexing.n_halo,
                dtype=Float,
            )
            full_size_xyzi_halo_spec = quantity_factory.get_quantity_halo_spec(
                dims=[I_DIM, J_DIM, K_INTERFACE_DIM],
                n_halo=grid_indexing.n_halo,
                dtype=Float,
            )
            full_size_xiyiz_halo_spec = quantity_factory.get_quantity_halo_spec(
                dims=[I_INTERFACE_DIM, J_INTERFACE_DIM, K_DIM],
                n_halo=grid_indexing.n_halo,
                dtype=Float,
            )

            # Build the HaloUpdater. We could build one updater per specification group
            # but because of call overlap between different variable, we kept the
            # straightforward solution of one HaloUpdater per group of updated variable.
            # It also makes the code in call() more readable
            # [DaCe] Wrapping call to a DaCe readable halo updater
            #        Biggest parsing issue is that DaCe cannot do
            #        quantities at runtime paradigm
            self.q_con__cappa = WrappedHaloUpdater(
                comm.get_scalar_halo_updater([full_size_xyz_halo_spec] * 2),
                dict(q_con=state.q_con, cappa=cappa),
                ["q_con", "cappa"],
            )
            self.delp__pt = WrappedHaloUpdater(
                comm.get_scalar_halo_updater([full_size_xyz_halo_spec] * 2),
                state,
                ["delp", "pt"],
            )
            self.u__v = WrappedHaloUpdater(
                comm.get_vector_halo_updater(
                    [full_size_xyiz_halo_spec], [full_size_xiyz_halo_spec]
                ),
                state,
                ["u"],
                ["v"],
            )
            self.w = WrappedHaloUpdater(
                comm.get_scalar_halo_updater([full_size_xyz_halo_spec]),
                state,
                ["w"],
            )
            self.gz = WrappedHaloUpdater(
                comm.get_scalar_halo_updater([full_size_xyzi_halo_spec]),
                {"gz": gz},
                ["gz"],
            )
            self.delp__pt__q_con = WrappedHaloUpdater(
                comm.get_scalar_halo_updater([full_size_xyz_halo_spec] * 3),
                state,
                ["delp", "pt", "q_con"],
            )
            self.zh = WrappedHaloUpdater(
                comm.get_scalar_halo_updater([full_size_xyzi_halo_spec]),
                {"zh": zh},
                ["zh"],
            )
            self.divgd = WrappedHaloUpdater(
                comm.get_scalar_halo_updater([full_size_xiyiz_halo_spec]),
                {"divgd": divgd},
                ["divgd"],
            )
            self.heat_source = WrappedHaloUpdater(
                comm.get_scalar_halo_updater([full_size_xyz_halo_spec]),
                {"heat_source": heat_source},
                ["heat_source"],
            )
            if grid_indexing.domain[0] == grid_indexing.domain[1]:
                full_3Dfield_2pts_halo_spec = quantity_factory.get_quantity_halo_spec(
                    dims=[I_DIM, J_DIM, K_INTERFACE_DIM],
                    n_halo=2,
                    dtype=Float,
                )
                self.pkc = WrappedHaloUpdater(
                    comm.get_scalar_halo_updater([full_3Dfield_2pts_halo_spec]),
                    {"pkc": pkc},
                    ["pkc"],
                )
            else:
                self.pkc = WrappedHaloUpdater(
                    comm.get_scalar_halo_updater([full_size_xyzi_halo_spec]),
                    {"pkc": pkc},
                    ["pkc"],
                )
            self.uc__vc = WrappedHaloUpdater(
                comm.get_vector_halo_updater(
                    [full_size_xiyz_halo_spec], [full_size_xyiz_halo_spec]
                ),
                state,
                ["uc"],
                ["vc"],
            )
            self.interface_uc__vc = WrappedHaloUpdater(
                None, state, ["u"], ["v"], comm=comm
            )

    def __init__(
        self,
        comm: Communicator,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        grid_data: GridData,
        damping_coefficients: DampingCoefficients,
        grid_type,
        nested,
        stretched_grid,
        config: AcousticDynamicsConfig,
        phis: FloatFieldIJ,
        state,  # [DaCe] hack to get around quantity as parameters for halo updates
        metric_terms: MetricTerms | None = None,
    ):
        """
        Args:
            comm: object for tile or cubed-sphere inter-process communication
            stencil_factory: creates stencils
            quantity_factory: creates quantities
            grid_data: metric terms defining the grid
            damping_coefficients: damping configuration
            grid_type: grid geometry used
            nested: if the grid contains a nested, high-res region
            stretched_grid: if the grid is stretched so tile faces cover different areas
            config: configuration settings
            pfull: atmospheric Eulerian grid reference pressure (Pa)
            phis: surface geopotential height
        """
        super().__init__(stencil_factory)

        grid_indexing = stencil_factory.grid_indexing
        self.config = config
        self.hydrostatic = config.hydrostatic
        if config.d_ext != 0:
            raise RuntimeError("Acoustics (dyn_core): d_ext != 0 is not implemented")
        if config.beta != 0:
            raise RuntimeError(
                "Acoustics (dyn_core): beta != 0 is not implemented (split_p_grad, etc.)"
            )
        if config.beta < -0.1:
            raise RuntimeError(
                "Acoustics (dyn_core): beta < 0.1 is not implemented (one_grad_p, etc.)"
            )
        if config.use_logp:
            raise RuntimeError("Acoustics (dyn_core): use_logp=True is not implemented")
        self._da_min = damping_coefficients.da_min
        self.grid_data = grid_data
        self._ptop = grid_data.ptop
        self._pfull = grid_data.p
        self._nk_heat_dissipation = get_nk_heat_dissipation(
            config.d_grid_shallow_water,
            npz=grid_indexing.domain[2],
        )
        self.nonhydrostatic_pressure_gradient = (
            nh_p_grad.NonHydrostaticPressureGradient(
                stencil_factory,
                quantity_factory=quantity_factory,
                grid_data=grid_data,
                grid_type=config.grid_type,
                use_logp=config.use_logp,
            )
        )
        self._akap = Float(constants.KAPPA)

        # Locals
        self._make_locals(quantity_factory)
        self._make_persistent_temporaries(quantity_factory)

        column_namelist = d_sw.get_column_namelist(
            config.d_grid_shallow_water, quantity_factory=quantity_factory
        )
        if not config.hydrostatic:
            # To write lower dimensional storages, these need to be 3D
            # then converted to lower dimensional
            self._dp_ref = grid_data.dp_ref
            self._zs = quantity_factory.zeros(
                [I_DIM, J_DIM],
                units="m",
                dtype=Float,
            )
            # Fortran reads in _all_ data - including potentially
            # unitialized (HUGE_R) edges and corner values!
            self._zs[:] = phis[:] * constants.RGRAV

            self.update_height_on_d_grid = updatedzd.UpdateHeightOnDGrid(
                stencil_factory,
                quantity_factory=quantity_factory,
                damping_coefficients=damping_coefficients,
                grid_data=grid_data,
                grid_type=grid_type,
                hord_tm=config.hord_tm,
                column_namelist=column_namelist,
                dz_min=Float(config.dz_min),
            )
            self.vertical_solver = NonhydrostaticVerticalSolver(
                stencil_factory,
                quantity_factory=quantity_factory,
                config=config.riemann,
            )
            self.vertical_solver_cgrid = NonhydrostaticVerticalSolverCGrid(
                stencil_factory, quantity_factory=quantity_factory, p_fac=config.p_fac
            )
            origin, domain = grid_indexing.get_origin_domain(
                [I_DIM, J_DIM, K_INTERFACE_DIM], halos=(2, 2)
            )
            self._compute_geopotential_stencil = stencil_factory.from_origin_domain(
                compute_geopotential,
                origin=origin,
                domain=domain,
            )
        self.dgrid_shallow_water_lagrangian_dynamics = (
            d_sw.DGridShallowWaterLagrangianDynamics(
                stencil_factory,
                quantity_factory=quantity_factory,
                grid_data=grid_data,
                damping_coefficients=damping_coefficients,
                column_namelist=column_namelist,
                nested=nested,
                stretched_grid=stretched_grid,
                config=config.d_grid_shallow_water,
            )
        )

        self.cgrid_shallow_water_lagrangian_dynamics = CGridShallowWaterDynamics(
            stencil_factory,
            quantity_factory=quantity_factory,
            grid_data=grid_data,
            nested=nested,
            grid_type=config.grid_type,
            nord=config.nord,
        )

        self._gz_from_surface_height_and_thickness = stencil_factory.from_origin_domain(
            gz_from_surface_height_and_thicknesses,
            origin=grid_indexing.origin_compute(),
            domain=grid_indexing.domain_compute(add=(0, 0, 1)),
        )
        self._interface_pressure_from_toa_pressure_and_thickness = (
            stencil_factory.from_origin_domain(
                interface_pressure_from_toa_pressure_and_thickness,
                origin=grid_indexing.origin_compute(add=(-1, -1, 0)),
                domain=grid_indexing.domain_compute(
                    add=(2, 2, 1)
                ),  # pem K+1 is the surface pressure
            )
        )
        self._omega_from_pe_pem = stencil_factory.from_dims_halo(
            omega_from_pe_pem,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._omega_from_mass_convergence = stencil_factory.from_dims_halo(
            omega_from_mass_convergence,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._cumulative_omega_sum = stencil_factory.from_dims_halo(
            cumulative_omega_sum,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._copy_delp_to_omga = stencil_factory.from_dims_halo(
            copy,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        if config.use_old_omega:
            self._adv_pe_for_omega = adv_pe.AdvectivePressureForOmega(
                stencil_factory,
                quantity_factory=quantity_factory,
                grid_data=grid_data,
                grid_type=config.grid_type,
                metric_terms=metric_terms,
            )

        self._p_grad_c_x = stencil_factory.from_origin_domain(
            p_grad_c_stencil_x,
            origin=grid_indexing.origin_compute(),
            domain=grid_indexing.domain_compute(add=(1, 0, 0)),
            externals={"hydrostatic": config.hydrostatic},
        )
        self._p_grad_c_y = stencil_factory.from_origin_domain(
            p_grad_c_stencil_y,
            origin=grid_indexing.origin_compute(),
            domain=grid_indexing.domain_compute(add=(0, 1, 0)),
            externals={"hydrostatic": config.hydrostatic},
        )

        self.update_geopotential_height_on_c_grid = (
            updatedzc.UpdateGeopotentialHeightOnCGrid(
                stencil_factory,
                quantity_factory=quantity_factory,
                area=grid_data.area,
                dp_ref=grid_data.dp_ref,
                grid_type=config.grid_type,
                dz_min=Float(config.dz_min),
            )
        )

        ax_offsets_pe = grid_indexing.axis_offsets(
            grid_indexing.origin_full(),
            grid_indexing.domain_full(add=(0, 0, 1)),
        )
        self._edge_pe_stencil = stencil_factory.from_origin_domain(
            pe_halo.edge_pe,
            origin=grid_indexing.origin_full(),
            domain=grid_indexing.domain_full(add=(0, 0, 1)),
            externals={**ax_offsets_pe},
            skip_passes=("PruneKCacheFills",),
        )
        """The stencil object responsible for updating the interface pressure"""

        self._do_del2cubed = self._nk_heat_dissipation != 0 and config.d_con > 1.0e-5

        if self._do_del2cubed:
            nf_ke = min(3, config.nord + 1)
            self._hyperdiffusion = HyperdiffusionDamping(
                stencil_factory,
                quantity_factory=quantity_factory,
                damping_coefficients=damping_coefficients,
                rarea=grid_data.rarea,
                nmax=nf_ke,
            )
        if config.rf_fast and config.tau > 0:
            self._rayleigh_damping = ray_fast.RayleighDamping(
                stencil_factory,
                quantity_factory,
                rf_cutoff=config.rf_cutoff,
                tau=config.tau,
                hydrostatic=config.hydrostatic,
            )
        self._apply_diffusive_heating = stencil_factory.from_origin_domain(
            temperature_adjust.apply_diffusive_heating,
            origin=grid_indexing.origin_compute(),
            domain=grid_indexing.restrict_vertical(
                nk=self._nk_heat_dissipation
            ).domain_compute(),
        )
        self._pk3_halo = PK3Halo(stencil_factory, quantity_factory)
        self._copy_stencil = stencil_factory.from_origin_domain(
            copy,
            origin=grid_indexing.origin_full(),
            domain=grid_indexing.domain_full(add=(0, 0, 1)),
        )

        # Halo updaters
        self._halo_updaters = AcousticDynamics._HaloUpdaters(
            comm,
            grid_indexing,
            quantity_factory,
            state,
            cappa=self.cappa,
            gz=self.gz,
            zh=self.zh,
            divgd=self.divgd,
            heat_source=self.heat_source,
            pkc=self.pkc,
        )

    def _make_persistent_temporaries(
        self,
        quantity_factory: QuantityFactory,
    ):
        """Define should memory that should be Local - but due to un-covered
        use case for orchestration (halo exchange, etc.) they are kept persistent."""

        self.heat_source = quantity_factory.zeros([I_DIM, J_DIM, K_DIM], "")
        self.cappa = quantity_factory.zeros([I_DIM, J_DIM, K_DIM], "")

        self.gz = quantity_factory.zeros([I_DIM, J_DIM, K_INTERFACE_DIM], "")
        self.pkc = quantity_factory.zeros([I_DIM, J_DIM, K_INTERFACE_DIM], "")
        self.zh = quantity_factory.zeros([I_DIM, J_DIM, K_INTERFACE_DIM], "")

        self.divgd = quantity_factory.zeros(
            [I_INTERFACE_DIM, J_INTERFACE_DIM, K_DIM], ""
        )

    def _make_locals(
        self,
        quantity_factory: QuantityFactory,
    ):
        """Make Local accssible on `self`"""

        # TODO: the dimensions of ut and vt may not be correct,
        #       because they are not used. double-check and correct as needed.
        self._ut = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])
        self._vt = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])
        # pem[:. :, -1] is the surface pressure
        self._pem = self.make_local(quantity_factory, [I_DIM, J_DIM, K_INTERFACE_DIM])
        self._pk3 = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])
        self._dpx = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])
        self._om2d = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM])

        self._ws3 = self.make_local(quantity_factory, [I_DIM, J_DIM])

        self._crx = self.make_local(quantity_factory, [I_INTERFACE_DIM, J_DIM, K_DIM])
        self._xfx = self.make_local(quantity_factory, [I_INTERFACE_DIM, J_DIM, K_DIM])

        self._cry = self.make_local(quantity_factory, [I_DIM, J_INTERFACE_DIM, K_DIM])
        self._yfx = self.make_local(quantity_factory, [I_DIM, J_INTERFACE_DIM, K_DIM])

    def __call__(
        self,
        state: dace.compiletime,  # ToDo: remove when DycoreState becomes a ndsl.State
        mfxd,
        mfyd,
        cxd,
        cyd,
        dpx,
        wsd,
        timestep: Float,  # time to step forward by in seconds
        n_map=1,  # [DaCe] replaces state.n_map
    ):
        # u, v, w, delz, delp, pt, pe, pk, phis, wsd, omga, ua, va, uc, vc, mfxd,
        # mfyd, cxd, cyd, pkz, peln, q_con, ak, bk, diss_estd, cappa, mdt, n_split,
        # akap, ptop, n_map, comm):
        end_step = n_map == self.config.k_split
        # dt = state.mdt / self.config.n_split
        dt_acoustic_substep = Float(timestep / self.config.n_split)
        dt2 = Float(0.5) * dt_acoustic_substep
        n_split = self.config.n_split
        # NOTE: In Fortran model the halo update starts happens in fv_dynamics, not here
        self._halo_updaters.q_con__cappa.start()
        self._halo_updaters.delp__pt.start()
        self._halo_updaters.u__v.start()
        self._halo_updaters.q_con__cappa.wait()

        # Zero-out data
        mfxd[:] = 0.0
        mfyd[:] = 0.0
        cxd[:] = 0.0
        cyd[:] = 0.0
        if n_map == 1:
            self.heat_source[3:-3, 3:-3, :] = 0.0
            state.diss_estd[3:-3, 3:-3, :] = 0.0

        if not self.hydrostatic:
            self._pk3[:] = HUGE_R
        self.gz[:] = HUGE_R

        # "acoustic" loop
        # called this because its timestep is usually limited by horizontal sound-wave
        # processes. Note this is often not the limiting factor near the poles, where
        # the speed of the polar night jets can exceed two-thirds of the speed of sound.
        for it in range(n_split):
            # the Lagrangian dynamics have two parts. First we advance the C-grid winds
            # by half a time step (c_sw). Then the C-grid winds are used to define
            # advective fluxes to advance the D-grid prognostic fields a full time step
            # (the rest of the routines).
            #
            # Along-surface flux terms (mass, heat, vertical momentum, vorticity,
            # kinetic energy gradient terms) are evaluated forward-in-time.
            #
            # The pressure gradient force and elastic terms are then evaluated
            # backwards-in-time, to improve stability.
            remap_step = False
            if self.config.breed_vortex_inline or (it == n_split - 1):
                remap_step = True
            if not self.config.hydrostatic:
                self._halo_updaters.w.start()
                if it == 0:
                    self._gz_from_surface_height_and_thickness(
                        self._zs,
                        state.delz,
                        self.gz,
                    )
                    self._halo_updaters.gz.start()
            if it == 0:
                self._halo_updaters.delp__pt.wait()

            if it == n_split - 1 and end_step:  # noqa: SIM102
                if self.config.use_old_omega:
                    self._interface_pressure_from_toa_pressure_and_thickness(
                        state.delp,
                        self._pem,
                        self._ptop,
                    )

            self._halo_updaters.u__v.wait()
            if not self.config.hydrostatic:
                self._halo_updaters.w.wait()

            # compute the c-grid winds at t + 1/2 timestep
            self.cgrid_shallow_water_lagrangian_dynamics(
                state.delp,
                state.pt,
                state.u,
                state.v,
                state.w,
                state.uc,
                state.vc,
                state.ua,
                state.va,
                self._ut,
                self._vt,
                self.divgd,
                state.omga,
                dt2,
            )

            # TODO: Computing the pressure gradient outside of C_SW was originally done
            # so that we could transpose into a vertical-first memory ordering for the
            # gz computation, now that we have gt4py we should pull this into C_SW.
            if self.config.nord > 0:
                self._halo_updaters.divgd.start()
            if not self.config.hydrostatic:
                # TODO: is there some way we can avoid aliasing gz and zh, so that
                # gz is always a geopotential and zh is always a height?
                if it == 0:
                    self._halo_updaters.gz.wait()
                    self._copy_stencil(
                        self.gz,
                        self.zh,
                    )
                else:
                    self._copy_stencil(
                        self.zh,
                        self.gz,
                    )
            if not self.config.hydrostatic:
                self.update_geopotential_height_on_c_grid(
                    zs=self._zs,
                    ut=self._ut,
                    vt=self._vt,
                    gz=self.gz,
                    ws=self._ws3,
                    dt=dt2,
                )
                # TODO (floriand): Due to DaCe VRAM pooling creating a memory
                # leak with the usage pattern of those two fields
                # We use the C_SW internal to workaround it e.g.:
                #  - self.cgrid_shallow_water_lagrangian_dynamics.delpc
                #  - self.cgrid_shallow_water_lagrangian_dynamics.ptc
                # DaCe has already a fix on their side and it awaits release
                # issue
                self.vertical_solver_cgrid(
                    dt2=dt2,
                    cappa=self.cappa,
                    ptop=self._ptop,
                    hs=state.phis,
                    ws=self._ws3,
                    ptc=self.cgrid_shallow_water_lagrangian_dynamics.ptc,
                    q_con=state.q_con,
                    delpc=self.cgrid_shallow_water_lagrangian_dynamics.delpc,
                    gz=self.gz,
                    pef=self.pkc,
                    w3=state.omga,
                )

            self._p_grad_c_x(
                rdxc=self.grid_data.rdxc,
                uc=state.uc,
                delpc=self.cgrid_shallow_water_lagrangian_dynamics.delpc,
                pkc=self.pkc,
                gz=self.gz,
                dt2=dt2,
            )
            self._p_grad_c_y(
                rdyc=self.grid_data.rdyc,
                vc=state.vc,
                delpc=self.cgrid_shallow_water_lagrangian_dynamics.delpc,
                pkc=self.pkc,
                gz=self.gz,
                dt2=dt2,
            )

            self._halo_updaters.uc__vc.start()
            if self.config.nord > 0:
                self._halo_updaters.divgd.wait()
            self._halo_updaters.uc__vc.wait()
            # use the computed c-grid winds to evolve the d-grid winds forward
            # by 1 timestep
            last_step = it == n_split - 1 and end_step
            if last_step and not self.config.use_old_omega:
                self._copy_delp_to_omga(state.delp, state.omga)
            self.dgrid_shallow_water_lagrangian_dynamics(
                delpc=self._vt,
                delp=state.delp,
                pt=state.pt,
                u=state.u,
                v=state.v,
                w=state.w,
                uc=state.uc,
                vc=state.vc,
                ua=state.ua,
                va=state.va,
                divgd=self.divgd,
                mfx=mfxd,
                mfy=mfyd,
                cx=cxd,
                cy=cyd,
                dpx=dpx,
                crx=self._crx,
                cry=self._cry,
                xfx=self._xfx,
                yfx=self._yfx,
                q_con=state.q_con,
                zh=self.zh,
                heat_source=self.heat_source,
                diss_est=state.diss_estd,
                dt=dt_acoustic_substep,
            )
            if last_step and not self.config.use_old_omega:
                self._omega_from_mass_convergence(
                    state.omga,
                    self._xfx,
                    self._yfx,
                    self.grid_data.rarea,
                    Float(1.0) / dt_acoustic_substep,
                )
            # note that uc and vc are not needed at all past this point.
            # they will be re-computed from scratch on the next acoustic timestep.

            self._halo_updaters.delp__pt__q_con.update()

            # Not used unless we implement other betas and alternatives to nh_p_grad
            # if self.namelist.d_ext > 0:
            #    raise 'Unimplemented namelist option d_ext > 0'

            # TODO: should the dycore have hydrostatic and non-hydrostatic modes,
            # or would we make a new class for the non-hydrostatic mode?
            if not self.config.hydrostatic:
                # without explicit arg names, numpy does not run
                self.update_height_on_d_grid(
                    surface_height=self._zs,
                    height=self.zh,
                    courant_number_x=self._crx,
                    courant_number_y=self._cry,
                    x_area_flux=self._xfx,
                    y_area_flux=self._yfx,
                    ws=wsd,
                    dt=dt_acoustic_substep,
                )
                self.vertical_solver(
                    last_call=remap_step,
                    dt=dt_acoustic_substep,
                    cappa=self.cappa,
                    ptop=self._ptop,
                    zs=self._zs,
                    ws=wsd,
                    delz=state.delz,
                    q_con=state.q_con,
                    delp=state.delp,
                    pt=state.pt,
                    zh=self.zh,
                    p=state.pe,
                    ppe=self.pkc,
                    pk3=self._pk3,
                    pk=state.pk,
                    log_p_interface=state.peln,
                    w=state.w,
                )

                self._halo_updaters.zh.start()
                self._halo_updaters.pkc.start()
                if remap_step:
                    # TODO: can this be moved to the start of the remapping routine?
                    self._edge_pe_stencil(state.pe, state.delp, self._ptop)
                if self.config.use_logp:
                    raise NotImplementedError(
                        "unimplemented namelist option use_logp=True"
                    )
                else:
                    self._pk3_halo(self._pk3, state.delp, self._ptop, self._akap)
            if not self.config.hydrostatic:
                self._halo_updaters.zh.wait()
                self._compute_geopotential_stencil(
                    self.zh,
                    self.gz,
                )
                self._halo_updaters.pkc.wait()

                self.nonhydrostatic_pressure_gradient(
                    u=state.u,
                    v=state.v,
                    pp=self.pkc,
                    gz=self.gz,
                    pk3=self._pk3,
                    delp=state.delp,
                    dt=dt_acoustic_substep,
                    ptop=self._ptop,
                    akap=self._akap,
                )

            if self.config.rf_fast and self.config.tau > 0:
                # TODO: Pass through ks, or remove, inconsistent representation vs
                # Fortran.
                self._rayleigh_damping(
                    u=state.u,
                    v=state.v,
                    w=state.w,
                    dp=self._dp_ref,
                    pfull=self._pfull,
                    dt=dt_acoustic_substep,
                    ptop=self._ptop,
                )

            if it != n_split - 1:
                # [DaCe] this should be a reuse of
                #        self._halo_updaters.u__v but it creates
                #        parameter generation issues, and therefore has been duplicated
                self._halo_updaters.u__v.start()
            else:
                if self.config.grid_type < 4:
                    self._halo_updaters.interface_uc__vc.interface()

            if last_step:
                if self.config.use_old_omega:
                    self._omega_from_pe_pem(
                        state.pe,
                        self._pem,
                        state.omga,
                        Float(1.0) / dt_acoustic_substep,
                    )
                    self._adv_pe_for_omega(
                        state.ua,
                        state.va,
                        self._pem,
                        state.omga,
                    )
                else:
                    self._cumulative_omega_sum(state.omga, self._om2d)

        if self._do_del2cubed:
            self._halo_updaters.heat_source.update()
            # TODO: move dependence on da_min into init of hyperdiffusion class
            cd = constants.CNST_0P20 * self._da_min
            # we want to diffuse the heat source from damping before we apply it,
            # so that we don't reinforce the same grid-scale patterns we're trying
            # to damp
            self._hyperdiffusion(self.heat_source, cd)
            if not self.config.hydrostatic:
                delt_time_factor = np.abs(
                    dt_acoustic_substep * Float(self.config.delt_max),
                    dtype=Float,
                )
                # TODO: it looks like state.pkz is being used as a temporary here,
                # and overwritten at the start of remapping. See if we can make it
                # an internal temporary of this stencil.
                self._apply_diffusive_heating(
                    state.delp,
                    state.delz,
                    self.cappa,
                    self.heat_source,
                    state.pt,
                    delt_time_factor,
                )
