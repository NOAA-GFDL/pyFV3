from ndsl import NDSLRuntime, StencilFactory
from ndsl.dsl.gt4py import __INLINED, PARALLEL, compile_assert, computation
from ndsl.dsl.gt4py import function as gtfunction
from ndsl.dsl.gt4py import horizontal, interval, region
from ndsl.dsl.typing import FloatField, FloatFieldIJ, Index3D
from ndsl.stencils import sign

from pyfv3.stencils import ppm


@gtfunction
def apply_flux(courant, q, fx1, mask):
    """
    Args:
        courant: any value whose sign is the same as the sign of
            the y-wind on cell corners
        q: scalar being transported, on y-centers
        fx1: flux of q in units of q, on y-interfaces
        mask: fx1 is multiplied by this before being applied
    """
    return q[0, -1, 0] + fx1 * mask if courant > 0.0 else q + fx1 * mask


@gtfunction
def fx1_fn(courant, br, b0, bl):
    """
    Args:
        courant: courant number, v * dt / dy (unitless)
        br: ???
        b0: br + bl
        bl: ???
    """
    if courant > 0.0:
        ret = (1.0 - courant) * (br[0, -1, 0] - courant * b0[0, -1, 0])
    else:
        ret = (1.0 + courant) * (bl + courant * b0)
    return ret


@gtfunction
def get_advection_mask(bl, b0, br):
    from __externals__ import j_end, j_start, mord

    if __INLINED(mord == 5):
        smt5 = bl * br < 0
    elif __INLINED(mord == -5):
        compile_assert(False)
    else:
        smt5 = (3.0 * abs(b0)) < abs(bl - br)
        # Fix edge issues
        with horizontal(region[:, j_start - 1], region[:, j_start]):
            smt5 = bl * br < 0.0
        with horizontal(region[:, j_end], region[:, j_end + 1]):
            smt5 = bl * br < 0.0

    if smt5[0, -1, 0] or smt5[0, 0, 0]:
        advection_mask = 1.0
    else:
        advection_mask = 0.0

    return advection_mask


@gtfunction
def get_flux(q: FloatField, courant: FloatField, al: FloatField):
    bl = al[0, 0, 0] - q[0, 0, 0]
    br = al[0, 1, 0] - q[0, 0, 0]
    b0 = bl + br

    advection_mask = get_advection_mask(bl, b0, br)
    fx1 = fx1_fn(courant, br, b0, bl)
    return apply_flux(courant, q, fx1, advection_mask)  # noqa


@gtfunction
def get_flux_ord8plus(
    q: FloatField, courant: FloatField, bl: FloatField, br: FloatField
):
    b0 = bl + br
    fx1 = fx1_fn(courant, br, b0, bl)
    return apply_flux(courant, q, fx1, 1.0)


@gtfunction
def dm_jord8plus(q: FloatField):
    yt = 0.25 * (q[0, 1, 0] - q[0, -1, 0])
    dqr = max(max(q, q[0, -1, 0]), q[0, 1, 0]) - q
    dql = q - min(min(q, q[0, -1, 0]), q[0, 1, 0])
    return sign(min(min(abs(yt), dqr), dql), yt)


@gtfunction
def al_jord8plus(q: FloatField, dm: FloatField):
    return 0.5 * (q[0, -1, 0] + q) + 1.0 / 3.0 * (dm[0, -1, 0] - dm)


@gtfunction
def blbr_jord8(q: FloatField, al: FloatField, dm: FloatField):
    yt = 2.0 * dm
    bl = -1.0 * sign(min(abs(yt), abs(al - q)), yt)
    br = sign(min(abs(yt), abs(al[0, 1, 0] - q)), yt)
    return bl, br


@gtfunction
def yt_dya_edge_0_base(q, dya):
    return 0.5 * (
        ((2.0 * dya + dya[0, -1]) * q - dya * q[0, -1, 0]) / (dya[0, -1] + dya)
        + ((2.0 * dya[0, 1] + dya[0, 2]) * q[0, 1, 0] - dya[0, 1] * q[0, 2, 0])
        / (dya[0, 1] + dya[0, 2])
    )


@gtfunction
def yt_dya_edge_1_base(q, dya):
    return 0.5 * (
        ((2.0 * dya[0, -1] + dya[0, -2]) * q[0, -1, 0] - dya[0, -1] * q[0, -2, 0])
        / (dya[0, -2] + dya[0, -1])
        + ((2.0 * dya + dya[0, 1]) * q - dya * q[0, 1, 0]) / (dya + dya[0, 1])
    )


@gtfunction
def yt_dya_edge_0(q, dya):
    from __externals__ import yt_minmax

    yt = yt_dya_edge_0_base(q, dya)
    if __INLINED(yt_minmax):
        minq = min(min(min(q[0, -1, 0], q), q[0, 1, 0]), q[0, 2, 0])
        maxq = max(max(max(q[0, -1, 0], q), q[0, 1, 0]), q[0, 2, 0])
        yt = min(max(yt, minq), maxq)
    return yt


@gtfunction
def yt_dya_edge_1(q, dya):
    from __externals__ import yt_minmax

    yt = yt_dya_edge_1_base(q, dya)
    if __INLINED(yt_minmax):
        minq = min(min(min(q[0, -2, 0], q[0, -1, 0]), q), q[0, 1, 0])
        maxq = max(max(max(q[0, -2, 0], q[0, -1, 0]), q), q[0, 1, 0])
        yt = min(max(yt, minq), maxq)
    return yt


@gtfunction
def compute_al(q: FloatField, dya: FloatFieldIJ):
    """
    Interpolate q at interface.

    Inputs:
        q: transported scalar centered along the y-direction
        dya: dy on A-grid (?)

    Returns:
        q interpolated to y-interfaces
    """
    from __externals__ import grid_type, j_end, j_start, jord

    compile_assert(jord < 8)

    al = ppm.p1 * (q[0, -1, 0] + q) + ppm.p2 * (q[0, -2, 0] + q[0, 1, 0])

    if __INLINED(grid_type < 3):
        with horizontal(region[:, j_start - 1], region[:, j_end]):
            al = ppm.c1 * q[0, -2, 0] + ppm.c2 * q[0, -1, 0] + ppm.c3 * q
        with horizontal(region[:, j_start], region[:, j_end + 1]):
            al = 0.5 * (
                (
                    (2.0 * dya[0, -1] + dya[0, -2]) * q[0, -1, 0]
                    - dya[0, -1] * q[0, -2, 0]
                )
                / (dya[0, -2] + dya[0, -1])
                + ((2.0 * dya[0, 0] + dya[0, 1]) * q[0, 0, 0] - dya[0, 0] * q[0, 1, 0])
                / (dya[0, 0] + dya[0, 1])
            )
        with horizontal(region[:, j_start + 1], region[:, j_end + 2]):
            al = ppm.c3 * q[0, -1, 0] + ppm.c2 * q[0, 0, 0] + ppm.c1 * q[0, 1, 0]

    if __INLINED(jord < 0):
        al = max(al, 0.0)

    return al


@gtfunction
def bl_br_edges(bl, br, q, dya, al, dm):
    from __externals__ import j_end, j_start

    # TODO(eddied): This temporary prevents race conditions in regions
    al_ip1 = al[0, 1, 0]

    with horizontal(region[:, j_start - 1]):
        # TODO(rheag) when possible
        # dm_left = dm_jord8plus(q[0, -1, 0])
        yt = 0.25 * (q - q[0, -2, 0])
        dqr = max(max(q[0, -1, 0], q[0, -2, 0]), q) - q[0, -1, 0]
        dql = q[0, -1, 0] - min(min(q[0, -1, 0], q[0, -2, 0]), q)
        dm_left = sign(min(min(abs(yt), dqr), dql), yt)
        yt_bl = ppm.s14 * dm_left + ppm.s11 * (q[0, -1, 0] - q) + q
        yt_br = yt_dya_edge_0(q, dya)

    with horizontal(region[:, j_start]):
        # TODO(rheag) when possible
        # dm_right = dm_jord8plus(q[0, 1, 0])
        yt = 0.25 * (q[0, 2, 0] - q)
        dqr = max(max(q[0, 1, 0], q), q[0, 2, 0]) - q[0, 1, 0]
        dql = q[0, 1, 0] - min(min(q[0, 1, 0], q), q[0, 2, 0])
        dm_right = sign(min(min(abs(yt), dqr), dql), yt)
        yt_bl = ppm.s14 * dm_left + ppm.s11 * (q[0, -1, 0] - q) + q
        yt_bl = yt_dya_edge_1(q, dya)
        yt_br = ppm.s15 * q + ppm.s11 * q[0, 1, 0] - ppm.s14 * dm_right

    with horizontal(region[:, j_start + 1]):
        yt_bl = ppm.s15 * q[0, -1, 0] + ppm.s11 * q - ppm.s14 * dm
        yt_br = al_ip1

    with horizontal(region[:, j_end - 1]):
        yt_bl = al
        yt_br = ppm.s15 * q[0, 1, 0] + ppm.s11 * q + ppm.s14 * dm

    with horizontal(region[:, j_end]):
        # TODO(rheag) when possible
        # dm_left_end = dm_jord8plus(q[0, -1, 0])
        yt = 0.25 * (q - q[0, -2, 0])
        dqr = max(max(q[0, -1, 0], q[0, -2, 0]), q) - q[0, -1, 0]
        dql = q[0, -1, 0] - min(min(q[0, -1, 0], q[0, -2, 0]), q)
        dm_left_end = sign(min(min(abs(yt), dqr), dql), yt)
        yt_bl = ppm.s15 * q + ppm.s11 * q[0, -1, 0] + ppm.s14 * dm_left_end
        yt_br = yt_dya_edge_0(q, dya)

    with horizontal(region[:, j_end + 1]):
        # TODO(rheag) when possible
        # dm_right_end = dm_jord8plus(q[0, 1, 0])
        yt = 0.25 * (q[0, 2, 0] - q)
        dqr = max(max(q[0, 1, 0], q), q[0, 2, 0]) - q[0, 1, 0]
        dql = q[0, 1, 0] - min(min(q[0, 1, 0], q), q[0, 2, 0])
        dm_right_end = sign(min(min(abs(yt), dqr), dql), yt)
        yt_bl = yt_dya_edge_1(q, dya)
        yt_br = ppm.s11 * (q[0, 1, 0] - q) - ppm.s14 * dm_right_end + q

    with horizontal(
        region[:, j_start - 1 : j_start + 2], region[:, j_end - 1 : j_end + 2]
    ):
        bl = yt_bl - q
        br = yt_br - q

    return bl, br


@gtfunction
def compute_blbr_ord8plus(q: FloatField, dya: FloatFieldIJ):
    from __externals__ import grid_type, j_end, j_start, jord

    dm = dm_jord8plus(q)
    al = al_jord8plus(q, dm)

    compile_assert(jord == 8)

    bl, br = blbr_jord8(q, al, dm)

    if __INLINED(grid_type < 3):
        bl, br = bl_br_edges(bl, br, q, dya, al, dm)

        with horizontal(
            region[:, j_start - 1 : j_start + 2], region[:, j_end - 1 : j_end + 2]
        ):
            bl, br = ppm.pert_ppm_standard_constraint_fcn(q, bl, br)

    return bl, br


def compute_y_flux(
    q: FloatField,
    courant: FloatField,
    dya: FloatFieldIJ,
    yflux: FloatField,
):
    """
    Args:
        q (in):
        courant (in):
        dya (in):
        yflux (out):
    """
    from __externals__ import mord

    with computation(PARALLEL), interval(...):
        if __INLINED(mord < 8):
            al = compute_al(q, dya)
            yflux = get_flux(q, courant, al)
        else:
            bl, br = compute_blbr_ord8plus(q, dya)
            yflux = get_flux_ord8plus(q, courant, bl, br)


class YPiecewiseParabolic(NDSLRuntime):
    """
    Fortran name is yppm

    `jord` is `hord_dp` which is hord for `δp`, `δz`, where:

    `δp`: Total air mass (including vapor and condensates)
        Equal to hydrostatic pressure depth of layer
    `δz`: Geometric layer depth (nonhydrostatic)

    Value explainers:
        5: Unlimited “fifth-order” scheme with weak 2∆x filter; fastest
            and least diffusive (“inviscid”)
        6: Intermediate-strength 2∆x filter. Gives best ACC and storm
            structure but weaker TCs (“minimally-diffusive”)
        8: Lin 2004 monotone PPM constraint (“monotonic”)
        9: Hunyh constraint: more expensive but less diffusive than #8
        -5: #5 with a positive-definite constraint

    Undocumented values implemented in Fortran: 7, 10, 11, 12, 13.

    The code below is capable of:
        - FV3-sphere grid (no single-tile periodic grid)
        - `jord` == 8 for monotonic behaviors OR
        - `jord` 5, 6
        - `jord` must be positive
    """

    def __init__(
        self,
        stencil_factory: StencilFactory,
        dya,
        grid_type: int,
        jord,
        origin: Index3D,
        domain: Index3D,
    ):
        # Dev note: this could be rewrote to split monotonic and not, or per-type of
        #           scheme as described above with compiler-time `jord` conditional to
        #           direct the code

        super().__init__(stencil_factory)

        # Arguments come from:
        # namelist.grid_type
        # grid.dya

        available_grid_options = [0, 4]
        if grid_type not in available_grid_options:
            raise NotImplementedError(
                "Y Piecewise Parabolic (yppm) configuration: "
                f"grid type {grid_type} not implemented. "
                f"Options are {available_grid_options}."
            )

        available_jords = [-6, 5, 6, 8]
        if jord not in available_jords:
            raise NotImplementedError(
                "Y Piecewise Parabolic (yppm) configuration: "
                f"jord {jord} not implemented. "
                f"Options are {available_jords}."
            )

        self._dya = dya
        ax_offsets = stencil_factory.grid_indexing.axis_offsets(origin, domain)
        self._compute_flux_stencil = stencil_factory.from_origin_domain(
            func=compute_y_flux,
            externals={
                "jord": jord,
                "mord": abs(jord),
                "yt_minmax": True,
                "j_start": ax_offsets["j_start"],
                "j_end": ax_offsets["j_end"],
                "grid_type": grid_type,
            },
            origin=origin,
            domain=domain,
        )

    def __call__(
        self,
        q_in: FloatField,
        c: FloatField,
        q_mean_advected_through_y_interface: FloatField,
    ):
        """
        Determine the mean value per area of q_in to be advected along y-interfaces.

        This is done by integrating a piecewise-parabolic svbgrid reconstruction
        of q_in along the y-direction over the segment of gridcell which
        will be advected.

        Multiplying this mean value by the area to be advected through the interface
        would give the flux of q through that interface.

        Args:
            q_in (in): scalar to be integrated
            c (in): Courant number (v*dt/dy) in y-direction defined on y-interfaces,
                indicates the fraction of the adjacent grid cell which will be
                advected through the interface in one timestep
            q_mean_advected_through_y_interface (out): defined on y-interfaces.
                mean value of scalar within the segment of gridcell to be advected
                through that interface in one timestep, in units of q_in
        """
        # in the Fortran version of this code, "x_advection" routines
        # were called "get_flux", while the routine which got the flux was called
        # fx1_fn. The final value was called yflux instead of q_out.
        self._compute_flux_stencil(
            q_in,
            c,
            self._dya,
            q_mean_advected_through_y_interface,
        )
        # bl and br are "edge perturbation values" as in equation 4.1
        # of the FV3 documentation
