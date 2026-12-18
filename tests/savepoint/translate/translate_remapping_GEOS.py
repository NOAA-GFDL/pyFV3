from types import SimpleNamespace

from f90nml import Namelist

from ndsl import Quantity, StencilFactory
from ndsl.constants import (
    I_DIM,
    I_INTERFACE_DIM,
    J_DIM,
    J_INTERFACE_DIM,
    K_DIM,
    K_INTERFACE_DIM,
)
from ndsl.dsl.typing import Float
from ndsl.stencils.testing import Grid, ParallelTranslateBaseSlicing
from ndsl.utils import safe_assign_array

from pyfv3 import DynamicalCoreConfig
from pyfv3.stencils.remapping_GEOS import LagrangianToEulerian_GEOS
from pyfv3.tracers import FVTracers, FVTracersAxisName, setup_fvtracers


class TranslateRemapping_GEOS(ParallelTranslateBaseSlicing):
    inputs = {
        "pe": {
            "name": "pe",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "No Units",
        },
        "delp": {
            "name": "delp",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "delz": {
            "name": "delz",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "q_con": {
            "name": "q_con",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "pt": {
            "name": "pt",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "cappa": {
            "name": "cappa",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "ps": {
            "name": "ps",
            "dims": [I_DIM, J_DIM],
            "units": "No Units",
        },
        "peln": {
            "name": "peln",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "No Units",
        },
        "ak": {
            "name": "ak",
            "dims": [K_INTERFACE_DIM],
            "units": "No Units",
        },
        "bk": {
            "name": "bk",
            "dims": [K_INTERFACE_DIM],
            "units": "No Units",
        },
        "pk": {
            "name": "pk",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "pkz": {
            "name": "pkz",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "w": {
            "name": "w",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "u": {
            "name": "u",
            "dims": [I_DIM, J_INTERFACE_DIM, K_DIM],
            "units": "No Units",
        },
        "v": {
            "name": "v",
            "dims": [I_INTERFACE_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "phis": {
            "name": "phis",
            "dims": [I_DIM, J_DIM],
            "units": "No Units",
        },
        "te_2d": {
            "name": "te_2d",
            "dims": [I_DIM, J_DIM],
            "units": "No Units",
        },
        "wsd": {
            "name": "wsd",
            "dims": [I_DIM, J_DIM],
            "units": "No Units",
        },
        "dp1": {
            "name": "dp1",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "pfull": {
            "name": "pfull",
            "dims": [K_DIM],
            "units": "No Units",
        },
    }
    outputs = {
        "pt": {
            "name": "pt",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "cappa": {
            "name": "cappa",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "delp": {
            "name": "delp",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "delz": {
            "name": "delz",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "w": {
            "name": "w",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "u": {
            "name": "u",
            "dims": [I_DIM, J_INTERFACE_DIM, K_DIM],
            "units": "No Units",
        },
        "v": {
            "name": "v",
            "dims": [I_INTERFACE_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "peln": {
            "name": "peln",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "No Units",
        },
        "pe": {
            "name": "pe",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "No Units",
        },
        "pk": {
            "name": "pk",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "pkz": {
            "name": "pkz",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "q_con": {
            "name": "q_con",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "dp1": {
            "name": "dp1",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "No Units",
        },
        "ps": {
            "name": "ps",
            "dims": [I_DIM, J_DIM],
            "units": "No Units",
        },
    }

    def __init__(
        self,
        grid: Grid,
        namelist: Namelist,
        stencil_factory: StencilFactory,
    ):
        super().__init__(grid, namelist, stencil_factory)

        self._base.in_vars["data_vars"] = {
            "tracers": {},
            "w": {
                "kend": grid.npz - 1,
            },
            "u": grid.y3d_domain_dict(),
            "v": grid.x3d_domain_dict(),
            "delz": {},
            "pt": {},
            "dp1": {},
            "delp": {},
            "cappa": {},
            "q_con": {},
            "pkz": grid.compute_dict(),
            "pk": {
                "istart": grid.is_,
                "iend": grid.ie,
                "jstart": grid.js,
                "jend": grid.je,
                "kend": grid.npz + 1,
            },
            "peln": {
                "istart": grid.is_,
                "iend": grid.ie,
                "jstart": grid.js,
                "jend": grid.je,
                "kaxis": 1,
                "kend": grid.npz,
            },
            "pe": {
                "istart": grid.is_ - 1,
                "iend": grid.ie + 1,
                "jstart": grid.js - 1,
                "jend": grid.je + 1,
                "kend": grid.npz + 1,
                "kaxis": 1,
            },
            "ps": {},
            "wsd": {
                "istart": grid.is_,
                "iend": grid.ie,
                "jstart": grid.js,
                "jend": grid.je,
            },
            "phis": {
                "istart": grid.isd,
                "iend": grid.ied,
                "jstart": grid.jsd,
                "jend": grid.jed,
            },
            "te_2d": {
                "istart": grid.is_,
                "iend": grid.ie,
                "jstart": grid.js,
                "jend": grid.je,
            },
            # column variables...
            "ak": {},
            "bk": {},
            "pfull": grid.compute_buffer_k_dict(),
        }
        self._base.in_vars["parameters"] = [
            "ptop",
            "akap",
            "zvir",
            "last_step",
            "consv_te",
            "mdt",
            "nq",
        ]
        self._base.out_vars = {}
        for k in [
            "tracers",
            "pe",
            "pkz",
            "pk",
            "peln",
            "pt",
            "cappa",
            "delp",
            "delz",
            "q_con",
            "u",
            "v",
            "w",
            "ps",
            "dp1",
        ]:
            self._base.out_vars[k] = self._base.in_vars["data_vars"][k]

        self.stencil_factory = stencil_factory
        self.quantity_factory = grid.quantity_factory

        self.stencil_factory = stencil_factory
        self.config = DynamicalCoreConfig.from_f90nml(namelist)
        self.grid = grid

        self._are_tracers_setup = False

        self._tracers = None

    def compute_sequential(self, inputs_list, communicator_list):
        print("No serial test available")

    def state_from_inputs_and_tracers(
        self, inputs: dict, tracers: FVTracers
    ) -> SimpleNamespace:
        input_storages = super().state_from_inputs(inputs)
        # Make tracers
        input_storages["tracers"] = tracers
        return SimpleNamespace(**input_storages)

    def outputs_from_state(self, state: dict):
        if len(self.outputs) == 0:
            return {}
        outputs = {}
        storages = {}
        for name, _properties in self.outputs.items():
            if isinstance(state[name], Quantity):
                storages[name] = state[name]
            elif len(self.outputs[name]["dims"]) > 0:
                storages[name] = state[name]  # assume it's a storage
            else:
                outputs[name] = state[name]  # scalar
        # Put tracers
        storages["tracers"] = state["tracers"][:-1, :-1, :-1, :]
        outputs.update(self._base.slice_output(storages))
        return outputs

    def compute_parallel(self, inputs, communicator):
        if not self._are_tracers_setup:
            self._are_tracers_setup = True
            setup_fvtracers(
                self.quantity_factory,
                inputs["tracers"].shape[3],
                {
                    "vapor": 0,
                    "liquid": 1,
                    "rain": 3,
                    "snow": 4,
                    "ice": 2,
                    "graupel": 5,
                    "cloud": 6,
                },
            )

        self._tracers = self.quantity_factory.empty(
            [I_DIM, J_DIM, K_DIM, FVTracersAxisName], ""
        )
        safe_assign_array(self._tracers[:-1, :-1, :-1, :], inputs["tracers"])
        inputs.pop("tracers")
        self._base.in_vars["data_vars"].pop("tracers")

        inputs["te_2d"] = inputs["te_2d"].astype(Float)
        state = self.state_from_inputs_and_tracers(inputs, self._tracers)

        l_to_e = LagrangianToEulerian_GEOS(
            self.stencil_factory,
            self.quantity_factory,
            self.config.remapping,
            communicator,
            self.grid.grid_data,
            state.pfull,
            self.config.adiabatic,
            self.config.nwat,
        )

        l_to_e(
            state.tracers,
            state.pt,
            state.delp,
            state.delz,
            state.peln,
            state.u,
            state.v,
            state.w,
            state.cappa,
            state.q_con,
            state.pkz,
            state.pk,
            state.pe,
            state.phis,
            state.te_2d,
            state.ps,
            state.wsd,
            state.ak,
            state.bk,
            state.dp1,
            state.ptop,
            state.akap,
            state.zvir,
            state.last_step,
            state.consv_te,
            state.mdt,
        )

        outputs = self.outputs_from_state(vars(state))
        return outputs
