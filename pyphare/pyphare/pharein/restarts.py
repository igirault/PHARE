import contextlib
import os
from pathlib import Path

import numpy as np

from pyphare.core import phare_utilities


def format_time(time):
    """
    0.006 == "00000.00600"
    """
    return f"{time:0>11.5f}"


def dump(simulator, time, time_step):
    new_restart_made = simulator.cpp_sim.dump_restarts(time, time_step)
    if new_restart_made:
        try_delete_obsolete_restarts(simulator)


def try_delete_obsolete_restarts(simulator):
    sim = simulator.simulation
    restart_options = sim.restart_options

    if "keep_last" not in restart_options:
        return  # nothing to do

    keep_last = restart_options["keep_last"]
    directory = restart_dir(restart_options)

    dirs = []
    for path_object in Path(directory).iterdir():
        if path_object.is_dir():
            with contextlib.suppress(ValueError):
                dirs.append(float(path_object.name))

    if len(dirs) < keep_last:
        return  # nothing to do

    dirs = sorted(dirs)
    to_rm = len(dirs) - keep_last
    assert to_rm >= 0

    import shutil

    for i in range(to_rm):
        try:
            shutil.rmtree(str(Path(directory) / format_time(dirs[i])))
        except OSError as e:
            import warnings

            warnings.warn(f"Failed to remove restart directory {dirs[i]}: {e}")


def restart_dir(restart_options):
    return restart_options.get("dir", "phare_outputs")


def restart_time(restart_options):
    if "restart_time" in restart_options:
        if restart_options["restart_time"] == "auto":
            return find_latest_time_from_restarts(restart_options)
        return restart_options["restart_time"]
    return None


def restored_time(restart_options):
    restart_options = restart_options or {}
    label = restart_options.get("restart_time")
    if label is None:
        return 0

    from pyphare import cpp

    etc = cpp.cpp_etc_lib()
    folder = etc.restart_path_for_time(restart_dir(restart_options), label)
    if not Path(folder).is_dir():
        return label
    return etc.restored_time(folder)


def find_latest_time_from_restarts(restart_options):
    directory = restart_dir(restart_options)
    if not Path(directory).is_dir():
        return None

    dirs = []
    for path_object in Path(directory).iterdir():
        if path_object.is_dir():
            with contextlib.suppress(ValueError):
                dirs.append(float(path_object.name))

    return None if len(dirs) == 0 else sorted(dirs)[-1]


# ------------------------------------------------------------------------------


def validate(sim):
    restart_options = sim.restart_options

    if "elapsed_timestamps" in restart_options:
        import datetime

        restart_options["elapsed_timestamps"] = [
            int(ts.total_seconds()) if isinstance(ts, datetime.timedelta) else ts
            for ts in phare_utilities.np_array_ify(
                restart_options["elapsed_timestamps"]
            )
        ]

        if not np.all(np.diff(restart_options["elapsed_timestamps"]) >= 0):
            raise RuntimeError(
                "Error: restart_options elapsed_timestamps not in ascending order)"
            )

    if "timestamps" in restart_options:
        init_time = sim.start_time()
        final_time = sim.time_stepper.final_time
        timestamps = phare_utilities.snap_to(
            phare_utilities.np_array_ify(restart_options["timestamps"]),
            init_time,
            final_time,
        )
        if sim.is_from_restart():
            timestamps = timestamps[timestamps != init_time]
        restart_options["timestamps"] = timestamps

        if np.any(timestamps < init_time):
            raise RuntimeError(
                f"Error: timestamp({timestamps[timestamps < init_time]}) "
                f"cannot be less than simulation.init_time({init_time}))"
            )
        if np.any(timestamps > final_time):
            raise RuntimeError(
                f"Error: timestamp({timestamps[timestamps > final_time]}) "
                f"cannot be greater than simulation.final_time({final_time}))"
            )
        if not np.all(np.diff(timestamps) >= 0):
            raise RuntimeError(
                "Error: restart_options timestamps not in ascending order)"
            )
        if sim.time_stepper.mode == "constant" and not phare_utilities.on_step_grid(
            timestamps, init_time, sim.time_stepper.time_step
        ):
            raise RuntimeError(
                "Error: restart_options timestamps is inconsistent with simulation.time_step"
                f" (steps of {sim.time_stepper.time_step} from start time {init_time})"
            )

        sim.restart_options["timestamps"] = conserve_existing(sim)


# ------------------------------------------------------------------------------


def conserve_existing(sim):
    """
    trim timestamps from array if files exist for that time and mode is "conserve"
    """

    restart_options = sim.restart_options
    timestamps = restart_options["timestamps"]

    if "mode" in restart_options and restart_options["mode"] == "conserve":
        from pyphare.cpp import cpp_etc_lib

        torm = []

        for i, time in enumerate(timestamps):
            restart_file = cpp_etc_lib().restart_path_for_time(
                sim.restart_file_path(), time
            )

            if os.path.exists(restart_file):
                torm += [i]

        for i in reversed(torm):
            timestamps = np.delete(timestamps, i)

    return timestamps


# ------------------------------------------------------------------------------


def restart_kind(time_folder, mpi_size, curr_max_levels, prev_max_levels, force=False):
    import glob

    if curr_max_levels < prev_max_levels:
        raise ValueError(
            f"max_nbr_levels ({curr_max_levels}) cannot be lower than the restarted run's ({prev_max_levels})"
        )
    root = os.path.join(time_folder, "restore.000000")
    if not glob.glob(os.path.join(root, "nodes.*")):
        raise ValueError(f"no nodes.* folder in {root}")
    native = os.path.isdir(os.path.join(root, f"nodes.{mpi_size:07d}"))
    if force or not native or curr_max_levels > prev_max_levels:
        return "any_rank_count"
    return "native"


def warn_regrid_parity(refinement, max_nbr_levels, step):
    if refinement != "tagging" or max_nbr_levels < 2 or step < 0 or step % 2 == 0:
        return
    import warnings

    warnings.warn(
        f"restarting a tagging run on another number of ranks or with more levels from the "
        f"odd step {step}: level 0 regrids on the even steps of the restarted run, one step "
        f"later than in the run that wrote the restart, so the two runs part after the first "
        f"regrid. Write restarts on even steps to restart exactly.",
        stacklevel=2,
    )


def is_restartable_compared_to(curr_sim, prev_sim, any_rank_count=False):
    import operator

    failed = []

    def _do(op, keys):
        for key in keys:
            curr = getattr(curr_sim, key)
            prev = getattr(prev_sim, key)
            if np.any([op(curr, prev)]):
                failed.append((key, curr, prev, op))

    # use negative operator for printing
    _do(operator.ne, ["cells", "dl"])
    _do(operator.lt if any_rank_count else operator.ne, ["max_nbr_levels"])

    if failed:
        print("ERROR: Simulation not restartable - variable mismatch")
        for key, curr, prev, op in failed:
            print(f"{key} current({curr}) {op.__name__} previous({prev})")

    return not failed
