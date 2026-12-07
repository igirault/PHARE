import sys
import unittest

import numpy as np

import pyphare.pharein as ph
from pyphare import cpp
from pyphare.pharesee.hierarchy.fromh5 import get_all_available_quantities_from_h5
from pyphare.pharesee.hierarchy.hierarchy_utils import (
    hierarchy_compare,
    single_patch_for_LO,
)
from pyphare.simulator.simulator import Simulator
from tests.diagnostic import dump_all_diags
from tests.simulator import SimulatorTest
from tests.simulator.test_restarts import setup_model

time_step = 0.001
write_steps = 5
restart_step = 2
reinit_steps = write_steps - restart_step
restart_time = restart_step * time_step

base_dir = "phare_outputs/init_from_restart"
write_dir = f"{base_dir}/write"
reinit_dir = f"{base_dir}/reinit"

MODE = "reinit"


def make_sim(time_step_nbr, diag_dir, **kwargs):
    ph.global_vars.sim = None
    sim = ph.Simulation(
        time_step_nbr=time_step_nbr,
        time_step=time_step,
        cells=200,
        dl=0.3,
        diag_options=dict(
            format="phareh5", options=dict(dir=diag_dir, mode="overwrite")
        ),
        **kwargs,
    )
    model = setup_model(sim)
    timestamps = np.arange(time_step_nbr + 1) * time_step
    dump_all_diags(model.populations, timestamps=timestamps)
    return sim


def single_time_hierarchy(diag_dir, time, time_key=None):
    hier = get_all_available_quantities_from_h5(diag_dir, time)
    if time_key is not None:
        (key,) = hier.time_hier.keys()
        hier.time_hier = {time_key: hier.time_hier[key]}
    return hier


class InitFromRestartTest(SimulatorTest):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.simulator = None

    def tearDown(self):
        super().tearDown()
        if self.simulator is not None:
            self.simulator.reset()
        self.simulator = None
        ph.global_vars.sim = None

    def test_init_from_restart(self):
        if MODE == "write":
            self.write()
        else:
            self.reinit()

    def write(self):
        sim = make_sim(
            write_steps,
            write_dir,
            restart_options=dict(
                dir=write_dir, mode="overwrite", timestamps=[restart_time]
            ),
        )
        self.simulator = Simulator(sim)
        self.simulator.run()

    def reinit(self):
        self.register_diag_dir_for_cleanup(base_dir)
        sim = make_sim(
            reinit_steps,
            reinit_dir,
            init_options=dict(dir=write_dir, restart_time=restart_time),
        )
        self.simulator = Simulator(sim)
        self.simulator.run()

        if cpp.mpi_rank() > 0:
            return

        for step in range(reinit_steps + 1):
            reinit_hier = single_time_hierarchy(reinit_dir, step * time_step)
            (time_key,) = reinit_hier.time_hier.keys()
            write_hier = single_time_hierarchy(
                write_dir, restart_time + step * time_step, time_key
            )
            skip = [qty for qty in write_hier.quantities() if "Ghost" in qty]
            hiers = [
                single_patch_for_LO(h, None, skip) for h in (write_hier, reinit_hier)
            ]
            eqr = hierarchy_compare(*hiers, atol=1e-12)
            if not eqr:
                self.fail(f"step {step}: {eqr}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("write", "reinit"):
        MODE = sys.argv.pop(1)
    unittest.main()
