import math
import os
import unittest

import numpy as np

import pyphare.pharein as ph
from pyphare import cpp
from pyphare.core.gridlayout import mhdGhostNbrFromReconstruction
from pyphare.pharesee.hierarchy import hierarchy_from
from pyphare.simulator.simulator import Simulator, startMPI
from tests.simulator import SimulatorTest

ph.NO_GUI()

cells = (64, 64)
dl = (0.1, 0.1)
center = np.array((2.0, 3.2))
radius = 0.5
time_step = 1e-3
time_step_nbr = 20
final_time = time_step * time_step_nbr
timestamps = [0.0, final_time]
block = math.ceil(mhdGhostNbrFromReconstruction("linear") / 2)
g = block + 1
round_off = 1e-12
open_boundaries = {
    location: {"type": "open"} for location in ("xlower", "xupper", "ylower", "yupper")
}


def config(diag_dir, max_level, levels=3, clustering="tile", domain_boundaries=None):
    body = {
        "name": "body",
        "shape": "sphere",
        "center": tuple(center),
        "radius": radius,
        "condition_type": "fixed-state",
        "density": 2.0,
        "pressure": 0.5,
    }
    if max_level is not None:
        body["max_level"] = max_level
    boundaries = {}
    if domain_boundaries is not None:
        boundaries["domain_boundaries"] = domain_boundaries

    sim = ph.Simulation(
        smallest_patch_size=8,
        clustering=clustering,
        time_step=time_step,
        time_step_nbr=time_step_nbr,
        cells=cells,
        dl=dl,
        refinement="tagging",
        max_nbr_levels=levels,
        max_mhd_level=levels,
        tagging_threshold=0.05,
        hyper_resistivity=0.0,
        resistivity=0.0,
        diag_options={
            "format": "phareh5",
            "options": {"dir": diag_dir, "mode": "overwrite"},
        },
        strict=True,
        eta=0.0,
        nu=0.0,
        gamma=5.0 / 3.0,
        reconstruction="Linear",
        limiter="VanLeer",
        riemann="Rusanov",
        mhd_timestepper="TVDRK2",
        hall=False,
        model_options=["MHDModel"],
        pressure_floor=1e-3,
        inner_boundary=body,
        **boundaries,
    )

    ph.DipoleExternalField(position=tuple(center), moment=(0.0, -1.0), radius=0.05)

    def one(x, y):
        return 1.0 + 0.0 * x

    def zero(x, y):
        return 0.0 * x

    def b1y(x, y):
        return np.tanh((x - 5.0) / 0.2)

    ph.MHDModel(
        density=one, vx=zero, vy=zero, vz=zero, b1x=zero, b1y=b1y, b1z=zero, p=one
    )
    ph.MHDDiagnostics(quantity="rho", write_timestamps=timestamps)
    return sim


def level_cells(h5, time):
    hier = hierarchy_from(h5_filename=h5, times=time)
    levels = {}
    for ilvl, level in hier.levels(time).items():
        dx = dl[0] / 2**ilvl
        centres = []
        boxes = []
        for patch in level.patches:
            lo, up = np.array(patch.box.lower), np.array(patch.box.upper)
            boxes.append((lo, up))
            x = (np.arange(lo[0], up[0] + 1) + 0.5) * dx
            y = (np.arange(lo[1], up[1] + 1) + 0.5) * dx
            X, Y = np.meshgrid(x, y, indexing="ij")
            centres.append(np.stack((X.ravel(), Y.ravel()), axis=1))
        levels[ilvl] = (np.concatenate(centres), dx, boxes)
    return levels


def surface_distance(centres):
    return np.hypot(*(centres - center).T) - radius


def box_distance(lower, upper):
    nearest = np.clip(center, lower, upper)
    return np.hypot(*(nearest - center)) - radius


def grown_box_distances(levels, ilvl):
    dx = levels[ilvl][1]
    reach = g * 2 * dx
    return [
        box_distance(lo * dx - reach, (up + 1) * dx + reach)
        for lo, up in levels[ilvl][2]
    ]


def narrowest_patch(levels, ilvl):
    return min(int(min(up - lo + 1)) for lo, up in levels[ilvl][2])


class InnerBoundaryMaxLevelTest(SimulatorTest):
    def tearDown(self):
        super().tearDown()
        ph.global_vars.sim = None

    def _run(self, tag, max_level, levels=3, clustering="tile", domain_boundaries=None):
        diag_dir = f"phare_outputs/ib_max_level_{tag}"
        self.register_diag_dir_for_cleanup(diag_dir)
        sim = config(diag_dir, max_level, levels, clustering, domain_boundaries)
        Simulator(sim).run().reset()
        ph.global_vars.sim = None
        if cpp.mpi_rank() != 0:
            return None
        h5 = os.path.join(diag_dir, "mhd_rho.h5")
        return {t: level_cells(h5, t) for t in timestamps}

    def _on_rank_0(self, check):
        error = None
        if cpp.mpi_rank() == 0:
            try:
                check()
            except (AssertionError, KeyError, OSError, ValueError) as e:
                error = e

        if cpp.mpi_bcast_bool(error is not None):
            raise error if error is not None else RuntimeError("check failed on rank 0")

    def _check_stays_off_the_body(self, cells_by_level, top_level):
        for time, levels in cells_by_level.items():
            self.assertIn(top_level, levels, f"no level {top_level} at t={time}")
            for ilvl in range(2, top_level + 1):
                distance = min(grown_box_distances(levels, ilvl))
                self.assertGreater(distance, -round_off, f"level {ilvl} t={time}")

    def _check_no_thin_patch(self, cells_by_level, top_level):
        for time, levels in cells_by_level.items():
            for ilvl in range(2, top_level + 1):
                width = narrowest_patch(levels, ilvl)
                self.assertGreaterEqual(width, 2 * block, f"level {ilvl} t={time}")

    def test_level_two_stays_off_the_body(self):
        cells_by_level = self._run("capped", max_level=1)

        def check():
            self._check_stays_off_the_body(cells_by_level, 2)
            self._check_no_thin_patch(cells_by_level, 2)
            for time, levels in cells_by_level.items():
                self.assertLess(surface_distance(levels[1][0]).min(), 0.0, f"t={time}")

        self._on_rank_0(check)

    def test_level_two_reaches_the_body(self):
        cells_by_level = self._run("capped_reach", max_level=1)

        def check():
            levels = cells_by_level[final_time]
            dx1 = levels[1][1]
            nearest = surface_distance(levels[2][0]).min() / dx1
            self.assertLess(nearest, g + 2, f"nearest level 2 cell {nearest} dx1")

        self._on_rank_0(check)

    def test_berger_clustering_stays_off_the_body(self):
        cells_by_level = self._run("capped_berger", max_level=1, clustering="berger")

        def check():
            self._check_stays_off_the_body(cells_by_level, 2)
            self._check_no_thin_patch(cells_by_level, 2)

        self._on_rank_0(check)

    def test_levels_above_the_cap_stay_off_the_body_with_four_levels(self):
        cells_by_level = self._run("capped_l4", max_level=1, levels=4)

        def check():
            self._check_stays_off_the_body(cells_by_level, 3)
            self._check_no_thin_patch(cells_by_level, 3)

        self._on_rank_0(check)

    def test_open_boundaries_level_two_stays_off_the_body(self):
        cells_by_level = self._run(
            "capped_open", max_level=1, domain_boundaries=open_boundaries
        )

        def check():
            self._check_stays_off_the_body(cells_by_level, 2)

        self._on_rank_0(check)

    def test_without_max_level_level_two_covers_the_body(self):
        cells_by_level = self._run("free", max_level=None)

        def check():
            self._check_no_thin_patch(cells_by_level, 2)
            for time, levels in cells_by_level.items():
                self.assertLess(surface_distance(levels[2][0]).min(), 0.0, f"t={time}")

        self._on_rank_0(check)


if __name__ == "__main__":
    startMPI()
    unittest.main()
