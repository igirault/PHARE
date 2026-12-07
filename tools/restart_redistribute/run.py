#!/usr/bin/env python3
"""Driver for the restart-redistribute experiment.

python run.py --model hybrid|mhd --diag DIR [--save-restart DIR] [--load-restart DIR]
              [--refine boxes|tagging]
"""

import argparse

import numpy as np

import pyphare.pharein as ph
from pyphare.simulator.simulator import Simulator, startMPI

ph.NO_GUI()

DT = 0.001
RESTART_IDX = 10
NSTEPS = 20
CELLS = (40, 40)


def hybrid(args, common):
    sim = ph.Simulation(
        interp_order=1,
        dl=(0.3, 0.3),
        **common,
    )
    Lx, Ly = sim.simulation_domain()
    kx, ky = 2 * np.pi / Lx, 2 * np.pi / Ly

    def density(x, y):
        return 1.0 + 0.3 * np.cos(kx * x) * np.cos(ky * y)

    def bx(x, y):
        return 1.0

    def by(x, y):
        return 0.2 * np.sin(kx * x)

    def bz(x, y):
        return 0.1 * np.cos(ky * y)

    def vx(x, y):
        return 0.1 * np.sin(ky * y)

    def vy(x, y):
        return 0.1 * np.sin(kx * x)

    def vz(x, y):
        return 0.0

    def vth(x, y):
        return np.sqrt(0.1)

    model = ph.MaxwellianFluidModel(
        bx=bx,
        by=by,
        bz=bz,
        protons={
            "mass": 1,
            "charge": 1,
            "density": density,
            "vbulkx": vx,
            "vbulky": vy,
            "vbulkz": vz,
            "vthx": vth,
            "vthy": vth,
            "vthz": vth,
            "nbr_part_per_cell": 50,
            "init": {"seed": 1337},
        },
    )
    ph.ElectronModel(closure="isothermal", Te=0.12)

    import sys

    sys.path.insert(0, args.wt)
    from tests.diagnostic import dump_all_diags

    dump_all_diags(model.populations, timestamps=args.timestamps)
    return sim


def mhd(args, common):
    sim = ph.Simulation(
        dl=(1.0 / CELLS[0], 1.0 / CELLS[1]),
        max_mhd_level=2,
        hyper_resistivity=0.0,
        resistivity=0.0,
        hyper_mode="spatial",
        eta=0.0,
        nu=0.0,
        gamma=5.0 / 3.0,
        reconstruction="Linear",
        limiter="VanLeer",
        riemann="Rusanov",
        mhd_timestepper="TVDRK2",
        hall=False,
        model_options=["MHDModel"],
        **common,
    )
    B0 = 1.0 / np.sqrt(4.0 * np.pi)
    Lx, Ly = sim.simulation_domain()

    ph.MHDModel(
        density=lambda x, y: 25.0 / (36.0 * np.pi),
        vx=lambda x, y: -np.sin(2.0 * np.pi * y / Ly),
        vy=lambda x, y: np.sin(2.0 * np.pi * x / Lx),
        vz=lambda x, y: 0.0,
        bx=lambda x, y: -B0 * np.sin(2.0 * np.pi * y / Ly),
        by=lambda x, y: B0 * np.sin(4.0 * np.pi * x / Lx),
        bz=lambda x, y: 0.0,
        p=lambda x, y: 5.0 / (12.0 * np.pi),
    )
    ph.ElectromagDiagnostics(quantity="B", write_timestamps=args.timestamps)
    for quantity in ["rho", "V", "P"]:
        ph.MHDDiagnostics(quantity=quantity, write_timestamps=args.timestamps)
    return sim


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["hybrid", "mhd"], required=True)
    p.add_argument("--diag", required=True)
    p.add_argument("--save-restart")
    p.add_argument("--load-restart")
    p.add_argument("--refine", choices=["boxes", "tagging"], default="boxes")
    p.add_argument("--wt", required=True)
    args = p.parse_args()

    restart_time = DT * RESTART_IDX
    args.timestamps = DT * np.arange(RESTART_IDX, NSTEPS + 1)

    restart_options = {}
    if args.save_restart:
        restart_options = dict(
            dir=args.save_restart, mode="overwrite", timestamps=[restart_time]
        )
    if args.load_restart:
        restart_options = dict(
            dir=args.load_restart, mode="overwrite", restart_time=restart_time
        )

    if args.refine == "boxes":
        refine = dict(refinement_boxes={"L0": {"B0": [[10, 10], [29, 29]]}})
    else:
        refine = dict(refinement="tagging", max_nbr_levels=2, tagging_threshold=0.05)

    common = dict(
        time_step=DT,
        final_time=DT * NSTEPS,
        cells=CELLS,
        smallest_patch_size=6,
        largest_patch_size=12,
        diag_options=dict(
            format="phareh5", options=dict(dir=args.diag, mode="overwrite")
        ),
        restart_options=restart_options,
        **refine,
    )
    ph.global_vars.sim = None
    sim = hybrid(args, common) if args.model == "hybrid" else mhd(args, common)
    Simulator(sim).run().reset()


if __name__ == "__main__":
    startMPI()
    main()
