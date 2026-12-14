#
# Config-level validation tests for the time_step option (constant scalar vs adaptive dict).
# These only construct ph.Simulation (pharein) and never run the simulator, so they are cheap
# and need no cpp module / MPI / HighFive.
#

import unittest

import numpy as np

import pyphare.pharein as ph

# minimal valid geometry; time parameters are supplied per-test
baseArgs = dict(
    cells=np.array([20]),
    dl=0.3,
)

ADAPTIVE_INT_OPTIONS = ("fine_level_substeps_max", "level0_dt_shrink_max")


def mhd_simulation(time_step, **kwargs):
    args = dict(
        model_options=["MHDModel"],
        reconstruction="Linear",
        limiter="VanLeer",
        riemann="Rusanov",
        mhd_timestepper="TVDRK3",
        hall=False,
        eta=0.0,
        nu=0.0,
        gamma=5.0 / 3.0,
        max_mhd_level=1,
        time_step=time_step,
        final_time=1.0,
    )
    args.update(kwargs)
    return ph.Simulation(**args, **baseArgs)


class _DictPopulator:
    def __init__(self):
        self.values = {}

    def _add(self, path, value):
        self.values[path] = value

    def add_double(self, path, value):
        self._add(path, value)

    def add_int(self, path, value):
        self._add(path, value)

    def add_string(self, path, value):
        self._add(path, value)

    def add_enum_int(self, path, enum_name, value):
        self._add(path, value)


def populated(time_stepper):
    dp = _DictPopulator()
    time_stepper.populate_dict(dp)
    return dp.values


# pure pharein config validation: never runs the simulator, so no MPI / cpp module needed
class TimeStepValidation(unittest.TestCase):
    def setUp(self):
        ph.global_vars.sim = None

    def tearDown(self):
        ph.global_vars.sim = None

    # ---- constant (scalar time_step, default) ----------------------------------------------

    def test_constant_is_the_default(self):
        sim = ph.Simulation(time_step=0.001, time_step_nbr=10, **baseArgs)
        self.assertEqual(sim.time_stepper.mode, "constant")
        self.assertEqual(sim.time_stepper.time_step, 0.001)
        self.assertEqual(sim.time_stepper.time_step_nbr, 10)

    def test_constant_final_time_and_step(self):
        sim = ph.Simulation(time_step=0.001, final_time=1.0, **baseArgs)
        self.assertEqual(sim.time_stepper.mode, "constant")
        self.assertEqual(sim.time_stepper.time_step, 0.001)

    def test_constant_final_time_and_nbr_has_no_time_step_kwarg(self):
        sim = ph.Simulation(time_step_nbr=10, final_time=1.0, **baseArgs)
        self.assertEqual(sim.time_stepper.mode, "constant")
        self.assertEqual(sim.time_stepper.time_step_nbr, 10)

    def test_constant_dict_with_value(self):
        sim = ph.Simulation(
            time_step={"mode": "constant", "value": 0.001},
            time_step_nbr=10,
            **baseArgs,
        )
        self.assertEqual(sim.time_stepper.mode, "constant")
        self.assertEqual(sim.time_stepper.time_step, 0.001)
        self.assertEqual(sim.time_stepper.time_step_nbr, 10)

    def test_constant_dict_rejects_unknown_key(self):
        with self.assertRaises(ValueError):
            ph.Simulation(
                time_step={"mode": "constant", "dt": 0.001},  # key is "value"
                final_time=1.0,
                **baseArgs,
            )

    # ---- adaptive (dict time_step) ---------------------------------------------------------

    def test_adaptive_accepts_final_time_and_cfl(self):
        sim = ph.Simulation(
            time_step={"mode": "adaptive", "cfl": 0.4},
            final_time=1.0,
            **baseArgs,
        )
        self.assertEqual(sim.time_stepper.mode, "adaptive")
        self.assertEqual(sim.time_stepper.cfl, 0.4)
        self.assertEqual(sim.time_stepper.cfl_hyperbolic, 0.4)
        self.assertEqual(sim.time_stepper.final_time, 1.0)
        # with adaptive dt these are unknown ahead of the run
        self.assertFalse(hasattr(sim.time_stepper, "time_step"))
        self.assertFalse(hasattr(sim.time_stepper, "time_step_nbr"))

    def test_adaptive_cfl_diffusive_defaults_to_cfl(self):
        sim = ph.Simulation(
            time_step={"mode": "adaptive", "cfl": 0.4},
            final_time=1.0,
            **baseArgs,
        )
        self.assertEqual(sim.time_stepper.cfl_diffusive, 0.4)

    def test_adaptive_cfl_whistler_defaults_to_cfl(self):
        sim = ph.Simulation(
            time_step={"mode": "adaptive", "cfl": 0.4},
            final_time=1.0,
            **baseArgs,
        )
        self.assertEqual(sim.time_stepper.cfl_whistler, 0.4)

    def test_adaptive_cfl_whistler_explicit(self):
        sim = ph.Simulation(
            time_step={"mode": "adaptive", "cfl": 0.4, "cfl_whistler": 3.0},
            final_time=1.0,
            **baseArgs,
        )
        self.assertEqual(sim.time_stepper.cfl_hyperbolic, 0.4)
        self.assertEqual(sim.time_stepper.cfl_whistler, 3.0)

    def test_adaptive_cfl_whistler_rejects_non_positive(self):
        with self.assertRaises(ValueError):
            ph.Simulation(
                time_step={
                    "mode": "adaptive",
                    "cfl": 0.4,
                    "cfl_whistler": 0.0,
                },
                final_time=1.0,
                **baseArgs,
            )

    def test_adaptive_rejects_cfl_wave(self):
        with self.assertRaises(ValueError):
            ph.Simulation(
                time_step={"mode": "adaptive", "cfl_wave": 0.4},
                final_time=1.0,
                **baseArgs,
            )

    def test_adaptive_cfl_diffusive_explicit(self):
        sim = ph.Simulation(
            time_step={"mode": "adaptive", "cfl": 0.4, "cfl_diffusive": 0.2},
            final_time=1.0,
            **baseArgs,
        )
        self.assertEqual(sim.time_stepper.cfl_diffusive, 0.2)

    def test_adaptive_int_options_default_to_1000(self):
        sim = ph.Simulation(
            time_step={"mode": "adaptive", "cfl": 0.4},
            final_time=1.0,
            **baseArgs,
        )
        for key in ADAPTIVE_INT_OPTIONS:
            self.assertEqual(getattr(sim.time_stepper, key), 1000, key)

    def test_adaptive_int_options_explicit(self):
        for key in ADAPTIVE_INT_OPTIONS:
            ph.global_vars.sim = None
            sim = ph.Simulation(
                time_step={"mode": "adaptive", "cfl": 0.4, key: 50},
                final_time=1.0,
                **baseArgs,
            )
            self.assertEqual(getattr(sim.time_stepper, key), 50, key)

    def test_adaptive_int_options_accept_numpy_integer(self):
        for key in ADAPTIVE_INT_OPTIONS:
            ph.global_vars.sim = None
            sim = ph.Simulation(
                time_step={"mode": "adaptive", "cfl": 0.4, key: np.int64(50)},
                final_time=1.0,
                **baseArgs,
            )
            self.assertEqual(getattr(sim.time_stepper, key), 50, key)
            self.assertIs(type(getattr(sim.time_stepper, key)), int, key)

    def test_adaptive_int_options_reject_invalid(self):
        for key in ADAPTIVE_INT_OPTIONS:
            for value in (0, -3, 2.5, True):
                ph.global_vars.sim = None
                with self.assertRaises(ValueError, msg=f"{key}={value}"):
                    ph.Simulation(
                        time_step={"mode": "adaptive", "cfl": 0.4, key: value},
                        final_time=1.0,
                        **baseArgs,
                    )

    def test_adaptive_cfl_defaults_to_0_8(self):
        sim = ph.Simulation(time_step={"mode": "adaptive"}, final_time=1.0, **baseArgs)
        self.assertEqual(sim.time_stepper.cfl, 0.8)
        self.assertEqual(sim.time_stepper.cfl_hyperbolic, 0.8)
        self.assertEqual(sim.time_stepper.cfl_whistler, 0.8)
        self.assertEqual(sim.time_stepper.cfl_diffusive, 0.8)

    def test_adaptive_requires_final_time(self):
        with self.assertRaises(ValueError):
            ph.Simulation(time_step={"mode": "adaptive", "cfl": 0.4}, **baseArgs)

    def test_adaptive_rejects_time_step_nbr(self):
        with self.assertRaises(ValueError):
            ph.Simulation(
                time_step={"mode": "adaptive", "cfl": 0.4},
                final_time=1.0,
                time_step_nbr=10,
                **baseArgs,
            )

    def test_adaptive_rejects_non_positive_cfl(self):
        with self.assertRaises(ValueError):
            ph.Simulation(
                time_step={"mode": "adaptive", "cfl": 0.0},
                final_time=1.0,
                **baseArgs,
            )

    def test_adaptive_rejects_unknown_dict_key(self):
        with self.assertRaises(ValueError):
            ph.Simulation(
                time_step={"mode": "adaptive", "cfl": 0.4, "courant": 0.2},
                final_time=1.0,
                **baseArgs,
            )

    def test_adaptive_cfl_diffusive_rejects_non_positive(self):
        with self.assertRaises(ValueError):
            ph.Simulation(
                time_step={
                    "mode": "adaptive",
                    "cfl": 0.4,
                    "cfl_diffusive": 0.0,
                },
                final_time=1.0,
                **baseArgs,
            )

    def test_adaptive_rejects_final_time_before_restart_time(self):
        with self.assertRaises(RuntimeError):
            ph.Simulation(
                time_step={"mode": "adaptive", "cfl": 0.4},
                final_time=1.0,
                restart_options={"mode": "overwrite", "restart_time": 2.0},
                **baseArgs,
            )

    def test_adaptive_accepts_final_time_after_restart_time(self):
        sim = ph.Simulation(
            time_step={"mode": "adaptive", "cfl": 0.4},
            final_time=5.0,
            restart_options={"mode": "overwrite", "restart_time": 2.0},
            **baseArgs,
        )
        self.assertEqual(sim.time_stepper.final_time, 5.0)

    def test_adaptive_rejects_non_positive_cfl_hyperbolic(self):
        with self.assertRaises(ValueError):
            ph.Simulation(
                time_step={"mode": "adaptive", "cfl_hyperbolic": 0.0},
                final_time=1.0,
                **baseArgs,
            )

    # ---- adaptive with an MHD scheme ------------------------------------------------------

    def test_adaptive_mhd_coefficients_are_fractions_of_the_limits(self):
        sim = mhd_simulation(
            time_step={"mode": "adaptive", "cfl": 0.5, "cfl_whistler": 0.25},
            hall=True,
            eta=0.01,
            nu=0.02,
        )
        self.assertEqual(
            sim.time_stepper.limits,
            {
                "hyperbolic": 1.17,
                "whistler": 1.73,
                "diffusive": 2.51,
                "hyper_resistive": 2.51,
            },
        )
        values = populated(sim.time_stepper)
        self.assertAlmostEqual(
            values["simulation/time_step/cfl_hyperbolic"], 0.5 * 1.17
        )
        self.assertAlmostEqual(values["simulation/time_step/cfl_whistler"], 0.25 * 1.73)
        self.assertAlmostEqual(values["simulation/time_step/cfl_diffusive"], 0.5 * 2.51)
        self.assertAlmostEqual(
            values["simulation/time_step/cfl_hyper_resistive"], 0.5 * 2.51
        )

    def test_adaptive_without_mhd_passes_the_fractions(self):
        sim = ph.Simulation(
            time_step={"mode": "adaptive", "cfl": 0.5}, final_time=1.0, **baseArgs
        )
        values = populated(sim.time_stepper)
        self.assertEqual(values["simulation/time_step/cfl_hyperbolic"], 0.5)
        self.assertEqual(values["simulation/time_step/cfl_whistler"], 0.5)
        self.assertEqual(values["simulation/time_step/cfl_diffusive"], 0.5)
        self.assertEqual(values["simulation/time_step/cfl_hyper_resistive"], 0.5)

    def test_adaptive_hall_rejects_integrators_without_imaginary_reach(self):
        for integrator in ("Euler", "TVDRK2"):
            ph.global_vars.sim = None
            with (
                self.subTest(integrator=integrator),
                self.assertRaisesRegex(ValueError, "TVDRK3"),
            ):
                mhd_simulation(
                    time_step={"mode": "adaptive"},
                    hall=True,
                    mhd_timestepper=integrator,
                )

    def test_adaptive_euler_rejects_weno_reconstructions(self):
        with self.assertRaises(ValueError):
            mhd_simulation(
                time_step={"mode": "adaptive"},
                reconstruction="WENOZ",
                limiter="None",
                mhd_timestepper="Euler",
            )

    def test_constant_hall_tvdrk2_is_accepted(self):
        sim = mhd_simulation(time_step=0.001, hall=True, mhd_timestepper="TVDRK2")
        self.assertEqual(sim.time_stepper.mode, "constant")

    # ---- unknown mode ----------------------------------------------------------------------

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            ph.Simulation(
                time_step={
                    "mode": "variable",
                    "cfl": 0.4,
                },  # only "adaptive" is valid
                final_time=1.0,
                **baseArgs,
            )

    # ---- zero-duration run ------------------------------------------------------------------

    def test_zero_duration_accepts_initial_timestamp(self):
        sim = ph.Simulation(time_step=0.005, final_time=0.0, **baseArgs)
        self.assertEqual(sim.time_stepper.time_step_nbr, 0)
        self.assertEqual(sim.time_stepper.time_step, 1.0)
        diag = ph.ElectromagDiagnostics(quantity="B", write_timestamps=np.array([0.0]))
        np.testing.assert_array_equal(diag.write_timestamps, [0.0])

    def test_zero_duration_from_time_step_nbr(self):
        sim = ph.Simulation(time_step_nbr=0, final_time=0.0, **baseArgs)
        self.assertEqual(sim.time_stepper.time_step_nbr, 0)
        self.assertEqual(sim.time_stepper.time_step, 1.0)

    def test_zero_duration_after_restart_accepts_restart_timestamp(self):
        ph.Simulation(
            time_step=0.005,
            final_time=2.5,
            restart_options={"mode": "overwrite", "restart_time": 2.5},
            **baseArgs,
        )
        diag = ph.ElectromagDiagnostics(quantity="B", write_timestamps=np.array([2.5]))
        np.testing.assert_array_equal(diag.write_timestamps, [2.5])

    def test_zero_duration_rejects_timestamp_after_final_time(self):
        ph.Simulation(time_step=0.005, final_time=0.0, **baseArgs)
        with self.assertRaises(RuntimeError):
            ph.ElectromagDiagnostics(quantity="B", write_timestamps=np.array([0.005]))

    def test_off_grid_timestamp_still_rejected(self):
        ph.Simulation(time_step=0.005, final_time=1.0, **baseArgs)
        with self.assertRaises(RuntimeError):
            ph.ElectromagDiagnostics(quantity="B", write_timestamps=np.array([0.0012]))


if __name__ == "__main__":
    unittest.main()
