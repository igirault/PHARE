import glob
import os
import shutil
import sys
import unittest

import numpy as np

import pyphare.pharein as ph
from pyphare import cpp
from pyphare.core.box import Box1D, Box2D
from pyphare.pharesee.hierarchy.fromh5 import (
    get_all_available_quantities_from_h5,
    get_times_from_h5,
)
from pyphare.simulator.simulator import Simulator
from tests.diagnostic import dump_all_diags
from tests.simulator import SimulatorTest
from tests.simulator.restart_compare import (
    assert_levels_equal,
    level_cells,
    nbr_levels,
)
from tests.simulator.test_restarts import setup_model

MODE = "restore"
CASE = "hybrid1d_boxes"

out = "phare_outputs/any_rank"
CASES_DT = 0.001


def hybrid1d_boxes(time_step_nbr=None, refinement_boxes=None, **kwargs):
    sim = ph.Simulation(
        time_step_nbr=time_step_nbr,
        time_step=CASES_DT,
        cells=200,
        dl=0.3,
        refinement_boxes=refinement_boxes
        or {"L0": {"B0": Box1D(40, 119)}, "L1": {"B0": Box1D(100, 179)}},
        **kwargs,
    )
    model = setup_model(sim)
    return sim, model


def hybrid2d_model(sim, ppc=25):
    lx, ly = sim.simulation_domain()

    def S(x, x0, width):
        return 0.5 * (1 + np.tanh((x - x0) / width))

    def density(x, y):
        return 1.0 + 0.0 * x

    def bx(x, y):
        return 0.1 * np.cos(2 * np.pi * y / ly) + 0.0 * x

    def by(x, y):
        return -1.0 + 2.0 * (S(x, lx * 0.25, 1) - S(x, lx * 0.75, 1)) + 0.0 * y

    def bz(x, y):
        return 0.5 + 0.0 * x

    def vth(x, y):
        return 0.3 + 0.0 * x

    def zero(x, y):
        return 0.0 * x

    def vx(x, y):
        return 0.5 + 0.0 * x

    populations = {
        "protons": dict(mass=1, vbulkx=vx, init={"seed": 1337}),
        "alpha": dict(mass=4.0, vbulkx=zero, init={"seed": 2334}),
    }
    return ph.MaxwellianFluidModel(
        bx=bx,
        by=by,
        bz=bz,
        **{
            name: dict(
                charge=1,
                density=density,
                vbulky=zero,
                vbulkz=zero,
                vthx=vth,
                vthy=vth,
                vthz=vth,
                nbr_part_per_cell=ppc,
                **pop,
            )
            for name, pop in populations.items()
        },
    )


def hybrid2d_tagging(time_step_nbr=None, max_nbr_levels=2, **kwargs):
    sim = ph.Simulation(
        time_step_nbr=time_step_nbr,
        time_step=CASES_DT,
        cells=(40, 40),
        dl=(0.3, 0.3),
        max_nbr_levels=max_nbr_levels,
        refinement="tagging",
        **kwargs,
    )
    model = hybrid2d_model(sim)
    ph.ElectronModel(closure="isothermal", Te=0.12)
    return sim, model


def hybrid2d_tagging3(time_step_nbr=None, **kwargs):
    return hybrid2d_tagging(time_step_nbr, max_nbr_levels=3, **kwargs)


def mhd2d(
    time_step_nbr=None, adaptive=False, refinement_boxes=None, max_mhd_level=2, **kwargs
):
    cells = (40, 40)
    if adaptive:
        time = dict(time_step={"mode": "adaptive", "cfl_wave": 0.5}, final_time=0.02)
    else:
        time = dict(time_step=CASES_DT, time_step_nbr=time_step_nbr)
    sim = ph.Simulation(
        cells=cells,
        dl=(1.0 / cells[0], 1.0 / cells[1]),
        refinement_boxes=refinement_boxes or {"L0": {"B0": Box2D(10, 29)}},
        eta=0.0,
        nu=0.0,
        gamma=5.0 / 3.0,
        reconstruction="WENOZ",
        limiter="None",
        riemann="Rusanov",
        mhd_timestepper="TVDRK3",
        hall=False,
        model_options=["MHDModel"],
        max_mhd_level=max_mhd_level,
        **time,
        **kwargs,
    )

    b0 = 1.0 / np.sqrt(4.0 * np.pi)

    def density(x, y):
        return 25.0 / (36.0 * np.pi) + 0.0 * x

    def vx(x, y):
        return -np.sin(2.0 * np.pi * y)

    def vy(x, y):
        return np.sin(2.0 * np.pi * x)

    def bx(x, y):
        return -b0 * np.sin(2.0 * np.pi * y)

    def by(x, y):
        return b0 * np.sin(4.0 * np.pi * x)

    def zero(x, y):
        return 0.0 * x

    def p(x, y):
        return 5.0 / (12.0 * np.pi) + 0.0 * x

    ph.MHDModel(density=density, vx=vx, vy=vy, vz=zero, bx=bx, by=by, bz=zero, p=p)
    return sim, None


def mhd2d_adaptive(time_step_nbr=None, **kwargs):
    return mhd2d(adaptive=True, **kwargs)


def mhd2d_walls(time_step_nbr=None, **kwargs):
    return mhd2d(
        time_step_nbr,
        domain_boundaries={
            "ylower": {"type": "reflective"},
            "yupper": {"type": "open"},
        },
        **kwargs,
    )


def mhd2d_adaptive3(time_step_nbr=None, **kwargs):
    return mhd2d(
        adaptive=True,
        refinement_boxes={"L0": {"B0": Box2D(10, 29)}, "L1": {"B0": Box2D(30, 49)}},
        max_mhd_level=3,
        **kwargs,
    )


CASES = {
    "hybrid1d_boxes": dict(make=hybrid1d_boxes, dt=CASES_DT, steps=8, restart_step=4),
    "hybrid1d_boxes_odd": dict(
        make=hybrid1d_boxes, dt=CASES_DT, steps=8, restart_step=3
    ),
    "hybrid2d_tagging": dict(
        make=hybrid2d_tagging, dt=CASES_DT, steps=8, restart_step=4
    ),
    "hybrid2d_tagging3": dict(
        make=hybrid2d_tagging3, dt=CASES_DT, steps=8, restart_step=4
    ),
    "mhd2d": dict(make=mhd2d, dt=CASES_DT, steps=8, restart_step=4),
    "mhd2d_walls": dict(make=mhd2d_walls, dt=CASES_DT, steps=8, restart_step=4),
    "mhd2d_adaptive": dict(
        make=mhd2d_adaptive,
        restart_time=0.01,
        final_time=0.02,
        dumps=np.arange(0.0, 0.02 + 1e-12, 0.001),
    ),
    "mhd2d_adaptive3": dict(
        make=mhd2d_adaptive3,
        restart_time=0.01,
        final_time=0.02,
        dumps=np.arange(0.0, 0.02 + 1e-12, 0.001),
    ),
}

CONTROLS = {
    "more_levels": "hybrid1d_boxes",
    "no_index": "hybrid1d_boxes",
    "dropped_ghosts": "hybrid1d_boxes",
    "uncovered": "hybrid1d_boxes",
    "misaligned": "hybrid2d_tagging",
}

UNCOVERED_BOXES = {
    "L0": {"B0": Box1D(40, 139)},
    "L1": {"B0": Box1D(100, 179)},
}

MORE_LEVELS_BOXES = {
    "L0": {"B0": Box1D(40, 119)},
    "L1": {"B0": Box1D(100, 179)},
    "L2": {"B0": Box1D(240, 319)},
}


def adaptive(case):
    return "dt" not in case


def dump_diags(model, timestamps):
    if model is not None:
        dump_all_diags(model.populations, timestamps=timestamps)
        return
    for quantity in ph.MHDDiagnostics.mhd_quantities:
        ph.MHDDiagnostics(quantity=quantity, write_timestamps=timestamps)
    ph.ElectromagDiagnostics(quantity="B", write_timestamps=timestamps)


def make_sim(case, time_step_nbr, start_step, diag_dir, **kwargs):
    ph.global_vars.sim = None
    sim, model = case["make"](
        time_step_nbr,
        diag_options=dict(
            format="phareh5", options=dict(dir=diag_dir, mode="overwrite")
        ),
        **kwargs,
    )
    if adaptive(case):
        timestamps = case["dumps"]
    else:
        timestamps = (start_step + np.arange(time_step_nbr + 1)) * case["dt"]
    dump_diags(model, timestamps)
    return sim


def run(simulator):
    times = [simulator.currentTime()]
    while not simulator.cpp_sim.finished():
        simulator.advance()
        times.append(simulator.currentTime())
    return times


def written_times(diag_dir):
    path = sorted(glob.glob(f"{diag_dir}/*.h5"))[0]
    return get_times_from_h5(path)


def old_level_ghost_datasets(file):
    names = []
    file.visit(
        lambda key: (
            names.append(key)
            if key.split("/")[-1].startswith("levelGhostParticlesOld_")
            else None
        )
    )
    return names


def copy_on_rank_0(src, dst):
    if cpp.mpi_rank() == 0:
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)
    cpp.mpi_barrier()


class RestartAnyRankCountTest(SimulatorTest):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.simulator = None

    def tearDown(self):
        super().tearDown()
        if self.simulator is not None:
            self.simulator.reset()
        self.simulator = None
        ph.global_vars.sim = None

    def write(self, name):
        case = CASES[name]
        write_dir = f"{out}/{name}/write"
        if adaptive(case):
            sim = make_sim(
                case,
                None,
                0,
                write_dir,
                restart_options=dict(
                    dir=write_dir, mode="overwrite", timestamps=[case["restart_time"]]
                ),
            )
        else:
            sim = make_sim(
                case,
                case["steps"],
                0,
                write_dir,
                restart_options=dict(
                    dir=write_dir,
                    mode="overwrite",
                    timestamps=[case["restart_step"] * case["dt"]],
                ),
            )
        self.simulator = Simulator(sim).initialize()
        times = run(self.simulator)
        if cpp.mpi_rank() == 0:
            np.save(f"{write_dir}/times.npy", np.asarray(times))

    def restore(self, name, restore_dir, restart_dir=None, **kwargs):
        case = CASES[name]
        write_dir = f"{out}/{name}/write"
        restart_dir = restart_dir or write_dir
        if adaptive(case):
            sim = make_sim(
                case,
                None,
                0,
                restore_dir,
                restart_options=dict(
                    dir=restart_dir, mode="conserve", restart_time="auto"
                ),
                **kwargs,
            )
        else:
            sim = make_sim(
                case,
                case["steps"] - case["restart_step"],
                case["restart_step"],
                restore_dir,
                restart_options=dict(
                    dir=restart_dir,
                    mode="conserve",
                    restart_time=case["restart_step"] * case["dt"],
                ),
                **kwargs,
            )
        t0 = sim.start_time()
        self.simulator = Simulator(sim).initialize()
        self.assertEqual(self.simulator.currentTime(), t0)
        times = run(self.simulator)
        self.simulator.reset()
        self.simulator = None
        return t0, times

    def assert_restored_levels(self, write_dir, restore_dir, t0, levels=None):
        written = get_all_available_quantities_from_h5(write_dir, t0)
        restored = get_all_available_quantities_from_h5(restore_dir, t0)
        if levels is None:
            self.assertEqual(nbr_levels(written, t0), nbr_levels(restored, t0))
            levels = nbr_levels(written, t0)
        for ilvl in range(levels):
            self.assertEqual(
                level_cells(written, t0, ilvl), level_cells(restored, t0, ilvl)
            )

    def compare_after(self, write_dir, restore_dir, t0):
        failures = []
        reference = written_times(write_dir)
        for time in [t for t in written_times(restore_dir) if t >= t0]:
            if time not in reference:
                failures.append(f"t={time}: not written by the reference run")
                continue
            written = get_all_available_quantities_from_h5(write_dir, time)
            restored = get_all_available_quantities_from_h5(restore_dir, time)
            try:
                assert_levels_equal(
                    written, restored, time, time, atol=0 if time == t0 else 1e-12
                )
            except AssertionError as error:
                failures.append(f"t={time}: {error}")
        return failures

    def check_case(self, name):
        case = CASES[name]
        write_dir = f"{out}/{name}/write"
        restore_dir = f"{out}/{name}/restore_{cpp.mpi_size()}"
        t0, times = self.restore(name, restore_dir)
        if cpp.mpi_rank() > 0:
            return
        self.assert_restored_levels(write_dir, restore_dir, t0)
        failures = self.compare_after(write_dir, restore_dir, t0)
        if adaptive(case):
            reference = [float(t) for t in np.load(f"{write_dir}/times.npy")]
            self.assertIn(t0, reference)
            if times != reference[reference.index(t0) :]:
                failures.append(f"times {times} != {reference[reference.index(t0) :]}")
        if failures:
            self.fail("\n".join(failures))

    def check_more_levels(self):
        name = CONTROLS["more_levels"]
        write_dir = f"{out}/{name}/write"
        restore_dir = f"{out}/more_levels/restore_{cpp.mpi_size()}"
        t0, _ = self.restore(name, restore_dir, refinement_boxes=MORE_LEVELS_BOXES)
        if cpp.mpi_rank() > 0:
            return
        self.assert_restored_levels(write_dir, restore_dir, t0, levels=3)
        restored = get_all_available_quantities_from_h5(restore_dir, t0)
        self.assertEqual(nbr_levels(restored, t0), 4)

    def check_no_index(self):
        name = CONTROLS["no_index"]
        write_dir = f"{out}/{name}/write"
        restart_dir = f"{out}/no_index/restarts_{cpp.mpi_size()}"
        copy_on_rank_0(write_dir, restart_dir)
        if cpp.mpi_rank() == 0:
            import h5py

            for index in glob.glob(f"{restart_dir}/*/phare_index.h5"):
                os.remove(index)
            for path in glob.glob(f"{restart_dir}/*/restore.*/nodes.*/proc.*"):
                with h5py.File(path, "a") as file:
                    for attr in ("time", "step"):
                        if attr in file["phare"].attrs:
                            del file["phare"].attrs[attr]
        cpp.mpi_barrier()
        for folder in glob.glob(f"{restart_dir}/*/restore.000000"):
            self.assertEqual(
                cpp.cpp_etc_lib().restored_step(os.path.dirname(folder)),
                CASES[name]["restart_step"],
            )
        restore_dir = f"{out}/no_index/restore_{cpp.mpi_size()}"
        t0, _ = self.restore(name, restore_dir, restart_dir=restart_dir)
        if cpp.mpi_rank() > 0:
            return
        self.assertEqual(glob.glob(f"{restart_dir}/*/phare_index.h5"), [])
        self.assert_restored_levels(write_dir, restore_dir, t0)
        failures = self.compare_after(write_dir, restore_dir, t0)
        if failures:
            self.fail("\n".join(failures))

    def check_dropped_ghosts(self):
        import h5py

        name = CONTROLS["dropped_ghosts"]
        write_dir = f"{out}/{name}/write"
        restart_dir = f"{out}/dropped_ghosts/restarts_{cpp.mpi_size()}"
        copy_on_rank_0(write_dir, restart_dir)
        if cpp.mpi_rank() == 0:
            dropped = 0
            for path in glob.glob(f"{restart_dir}/*/restore.*/nodes.*/proc.*"):
                with h5py.File(path, "a") as file:
                    names = old_level_ghost_datasets(file)
                    for key in names:
                        del file[key]
                    dropped += len(names)
            self.assertGreater(dropped, 0)
        cpp.mpi_barrier()
        restore_dir = f"{out}/dropped_ghosts/restore_{cpp.mpi_size()}"
        t0, _ = self.restore(name, restore_dir, restart_dir=restart_dir)
        if cpp.mpi_rank() > 0:
            return
        time = t0 + CASES_DT
        written = get_all_available_quantities_from_h5(write_dir, time)
        restored = get_all_available_quantities_from_h5(restore_dir, time)
        with self.assertRaises(AssertionError):
            assert_levels_equal(written, restored, time, time, atol=1e-12)

    def check_uncovered(self):
        from pyphare.simulator import simulator

        name = CONTROLS["uncovered"]
        restore_dir = f"{out}/uncovered/restore_{cpp.mpi_size()}"
        simulator.exit_on_exception = False
        try:
            with self.assertRaises(ValueError) as raised:
                self.restore(name, restore_dir, refinement_boxes=UNCOVERED_BOXES)
            self.assertIn("RestartRestorer", str(raised.exception.__cause__))
        finally:
            simulator.exit_on_exception = True

    def check_misaligned(self):
        from pyphare.simulator import simulator

        name = CONTROLS["misaligned"]
        write_dir = f"{out}/{name}/write"
        restart_dir = f"{out}/misaligned/restarts_{cpp.mpi_size()}"
        copy_on_rank_0(write_dir, restart_dir)
        if cpp.mpi_rank() == 0:
            import h5py

            for path in glob.glob(f"{restart_dir}/*/phare_index.h5"):
                with h5py.File(path, "a") as file:
                    lower = file["level_0001/lower"][:]
                    lower[0][0] += 1
                    file["level_0001/lower"][...] = lower
        cpp.mpi_barrier()
        restore_dir = f"{out}/misaligned/restore_{cpp.mpi_size()}"
        simulator.exit_on_exception = False
        try:
            with self.assertRaises(ValueError) as raised:
                self.restore(name, restore_dir, restart_dir=restart_dir)
            self.assertIn(
                "not aligned with the refinement ratio",
                str(raised.exception.__cause__),
            )
        finally:
            simulator.exit_on_exception = True

    def test_restart_any_rank_count(self):
        if MODE == "write":
            self.write(CASE)
        elif CASE in CONTROLS:
            getattr(self, f"check_{CASE}")()
        else:
            self.check_case(CASE)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] in ("write", "restore"):
        MODE = sys.argv.pop(1)
        CASE = sys.argv.pop(1)
    unittest.main()
