import unittest

import numpy as np

import pyphare.pharein as ph
from pyphare.pharesee.run import Run
from pyphare.simulator.simulator import Simulator, startMPI

ph.NO_GUI()

ALPHA = np.pi / 6
COS, SIN = np.cos(ALPHA), np.sin(ALPHA)
N = 32
LO, HI = N // 4, 3 * N // 4 - 1
DL = ((1.0 / N) / COS, (1.0 / N) / SIN)
WIDTH = 0.005
NSTEPS = 12
DT = 0.2 / (4.0 / DL[0] + 4.0 / DL[1])
DIAG_DIR = "phare_outputs/mhd_prolongation/sharp_jump"
LIMITER = "minmod"


def inner(x, y):
    s = np.mod(x * COS + y * SIN, 1.0)
    return 0.5 * (np.tanh((s - 0.25) / WIDTH) - np.tanh((s - 0.75) / WIDTH))


def tangential(x, y):
    return 1.0 - 2.0 * inner(x, y)


def run_simulation(pressure_scale):
    ph.global_vars.sim = None
    diag_dir = f"{DIAG_DIR}_{pressure_scale}"
    timestamps = DT * np.arange(NSTEPS + 1)
    ph.Simulation(
        smallest_patch_size=8,
        time_step=DT,
        final_time=NSTEPS * DT,
        cells=(N, N),
        dl=DL,
        nesting_buffer=1,
        refinement="boxes",
        refinement_boxes={"L0": {"B0": [[LO, LO], [HI, HI]]}},
        max_mhd_level=2,
        refinement_limiter=LIMITER,
        eta=0.0,
        nu=0.0,
        gamma=5.0 / 3.0,
        reconstruction="Linear",
        limiter="VanLeer",
        riemann="Rusanov",
        mhd_timestepper="TVDRK3",
        hall=False,
        model_options=["MHDModel"],
        diag_options={
            "format": "phareh5",
            "options": {"dir": diag_dir, "mode": "overwrite"},
        },
    )
    ph.MHDModel(
        density=lambda x, y: 1.0 - 0.875 * inner(x, y),
        vx=lambda x, y: 0 * x,
        vy=lambda x, y: 0 * x,
        vz=lambda x, y: 0 * x,
        bx=lambda x, y: 0.75 * COS - tangential(x, y) * SIN,
        by=lambda x, y: 0.75 * SIN + tangential(x, y) * COS,
        bz=lambda x, y: 0 * x,
        p=lambda x, y: pressure_scale * (1.0 - 0.9 * inner(x, y)),
    )
    ph.MHDDiagnostics(quantity="P", write_timestamps=timestamps)
    simulator = Simulator(ph.global_vars.sim)
    simulator.run().reset()
    del simulator
    ph.global_vars.sim = None
    return Run(diag_dir), timestamps


def level_ghosts(data):
    """mask of the cells of the patch data, ghosts included, outside the refined box"""
    inside = [
        (index >= 2 * LO) & (index <= 2 * HI + 1)
        for index in (
            data.box.lower[d] - data.ghosts_nbr[d] + np.arange(data.dataset.shape[d])
            for d in range(2)
        )
    ]
    return ~np.outer(*inside)


def pressure_per_level(run, time):
    levels = run.GetMHDP(time, all_primal=False).levels(time)
    return {
        ilvl: [patch.patch_datas["mhdP"] for patch in level.patches]
        for ilvl, level in levels.items()
    }


class SharpJumpRefinementTest(unittest.TestCase):
    def test_refining_a_sharp_jump_keeps_the_pressure_positive(self):
        run, timestamps = run_simulation(pressure_scale=1.0)
        for time in timestamps:
            levels = pressure_per_level(run, time)
            self.assertEqual(len(levels), 2)
            for patch_datas in levels.values():
                for data in patch_datas:
                    pressure = np.asarray(data.dataset[:])
                    self.assertTrue(np.isfinite(pressure).all(), f"t={time}")
                    self.assertGreater(pressure.min(), 0.0, f"t={time}")

    def test_fine_ghosts_keep_a_positive_pressure_at_a_tenth_of_the_pressure(self):
        run, timestamps = run_simulation(pressure_scale=0.1)
        levels = pressure_per_level(run, timestamps[0])
        self.assertEqual(len(levels), 2)
        for data in levels[1]:
            pressure = np.asarray(data.dataset[:])[level_ghosts(data)]
            self.assertGreater(pressure.size, 0)
            self.assertTrue(np.isfinite(pressure).all())
            self.assertGreater(pressure.min(), 0.0)


if __name__ == "__main__":
    startMPI()
    unittest.main()
