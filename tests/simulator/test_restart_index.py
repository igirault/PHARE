import glob
import os
import unittest

import numpy as np

import pyphare.pharein as ph
from pyphare import cpp
from pyphare.core.box import Box1D
from pyphare.simulator.simulator import Simulator
from tests.simulator import SimulatorTest
from tests.simulator.test_restarts import setup_model

time_step = 0.001
restart_step = 2
out = "phare_outputs/restart_index"


def index_rows(h5, level_key):
    level = h5[level_key]
    return sorted(
        (tuple(lo), tuple(up), int(rank), int(local_id))
        for lo, up, rank, local_id in zip(
            level["lower"][:], level["upper"][:], level["rank"][:], level["local_id"][:]
        )
    )


def proc_rows(nodes_dir, level_key, dim):
    import h5py

    rows = []
    for path in sorted(glob.glob(f"{nodes_dir}/proc.*")):
        rank = int(path.rsplit(".", 1)[1])
        with h5py.File(path, "r") as h5:
            hier = h5["PHARE_hierarchy"]
            if level_key not in hier:
                continue
            for key, patch in hier[level_key].items():
                if not key.startswith(level_key + "-patch_"):
                    continue
                local_id = int(key.split("-patch_")[1].split("-")[0])
                box = patch["d_box"][0]
                rows.append(
                    (tuple(box["lo"][:dim]), tuple(box["hi"][:dim]), rank, local_id),
                )
    return sorted(rows)


class RestartIndexTest(SimulatorTest):
    def tearDown(self):
        super().tearDown()
        ph.global_vars.sim = None

    def test_restart_index(self):
        import h5py

        ph.global_vars.sim = None
        sim = ph.Simulation(
            time_step_nbr=4,
            time_step=time_step,
            cells=200,
            dl=0.3,
            refinement_boxes={"L0": {"B0": Box1D(50, 99)}},
            restart_options=dict(
                dir=out, mode="overwrite", timestamps=[restart_step * time_step]
            ),
        )
        setup_model(sim)
        simulator = Simulator(sim)
        simulator.run()
        simulator.reset()

        if cpp.mpi_rank() > 0:
            return

        time_folder = cpp.cpp_etc_lib().restart_path_for_time(
            out, restart_step * time_step
        )
        index_path = f"{time_folder}/phare_index.h5"
        self.assertTrue(os.path.exists(index_path))
        nodes_dir = f"{time_folder}/restore.000000/nodes.{cpp.mpi_size():07d}"

        with h5py.File(index_path, "r") as h5:
            self.assertEqual(h5.attrs["mpi_size"], cpp.mpi_size())
            self.assertEqual(h5.attrs["step"], restart_step)
            self.assertEqual(h5.attrs["time"], restart_step * time_step)
            self.assertEqual(h5.attrs["nbr_levels"], 2)
            for ilvl in range(2):
                level_key = f"level_{ilvl:04d}"
                rows = index_rows(h5, level_key)
                self.assertTrue(len(rows) > 0)
                self.assertEqual(rows, proc_rows(nodes_dir, level_key, h5.attrs["dim"]))

        for path in glob.glob(f"{nodes_dir}/proc.*"):
            with h5py.File(path, "r") as h5:
                self.assertEqual(h5["phare"].attrs["step"], restart_step)

        self.assertEqual(cpp.cpp_etc_lib().restored_step(time_folder), restart_step)
        np.testing.assert_equal(
            cpp.cpp_etc_lib().restored_time(time_folder), restart_step * time_step
        )


if __name__ == "__main__":
    unittest.main()
