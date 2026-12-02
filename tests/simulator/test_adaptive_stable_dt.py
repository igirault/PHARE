#!/usr/bin/env python3

import glob
import unittest

import numpy as np
from ddt import data, ddt, unpack

import pyphare.pharein as ph
from pyphare.pharein.stability_limits import (
    diffusive_limit,
    hyper_resistive_limit,
    hyperbolic_limit,
    whistler_limit,
)
from pyphare.simulator.simulator import Simulator, startMPI
from tests.simulator import SimulatorTest

V = (0.3, -0.2, 0.1)
B = (0.5, 0.4, 0.3)
P = 0.2
GAMMA = 5.0 / 3.0
CFL = 0.5
RECONSTRUCTION = "WENOZ"


def fast_magnetosonic(gamma, rho, b_dir, b2, p):
    sound = np.sqrt(gamma * p / rho)
    alfven_dir = np.sqrt(b_dir * b_dir / rho)
    alfven = np.sqrt(b2 / rho)
    c02 = sound * sound
    ca2 = alfven * alfven
    cadir2 = alfven_dir * alfven_dir
    return np.sqrt(
        (c02 + ca2) * 0.5
        + np.sqrt((c02 + ca2) * (c02 + ca2) - 4.0 * c02 * cadir2) * 0.5
    )


def whistler(k, rho, b2):
    v_a = np.sqrt(b2) / np.sqrt(rho)
    x = k / (2.0 * np.sqrt(rho))
    return v_a * (np.sqrt(1.0 + x * x) + x)


def expected_dt(
    hall,
    dl,
    rho0,
    eta,
    nu,
    hyper_mode,
    integrator,
    f_hyperbolic,
    f_whistler,
    f_diffusive,
    whistler_factor=1.0,
    v=V,
):
    c_h = f_hyperbolic * hyperbolic_limit(RECONSTRUCTION, integrator)
    c_w = f_whistler * (whistler_limit(integrator) or 1.0)
    c_d = f_diffusive * diffusive_limit(integrator)
    c_nu = f_diffusive * hyper_resistive_limit(integrator)
    b2 = sum(b * b for b in B)
    inv_dt = 0.0
    for d, dx in enumerate(dl):
        cf = fast_magnetosonic(GAMMA, rho0, B[d], b2, P)
        inv_dt += (abs(v[d]) + cf) / (c_h * dx)
        if hall:
            k = 2.0 / dx
            inv_dt += (
                whistler_factor * k * (whistler(k, rho0, b2) - np.sqrt(b2 / rho0)) / c_w
            )
        inv_dt += 4.0 * eta / (c_d * dx * dx)
    if nu > 0:
        dx_min = min(dl)
        kappa = (
            nu * dx_min * dx_min * (np.sqrt(b2) / rho0 + 1.0)
            if hyper_mode == "spatial"
            else nu
        )
        inv_dt += kappa * sum(4.0 / (dx * dx) for dx in dl) ** 2 / c_nu
    return 1.0 / inv_dt


class AdaptiveDtCase(SimulatorTest):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.simulator = None

    def tearDown(self):
        super().tearDown()
        if self.simulator is not None:
            self.simulator.reset()
        self.simulator = None
        ph.global_vars.sim = None

    def uniform_simulation(
        self,
        hall,
        dl,
        max_mhd_level=1,
        time_step=None,
        eta=0.0,
        nu=0.0,
        hyper_mode="spatial",
        integrator="TVDRK3",
        **kwargs,
    ):
        ph.global_vars.sim = None
        return ph.Simulation(
            interp_order=None,
            model_options=["MHDModel"],
            reconstruction=RECONSTRUCTION,
            limiter="None",
            riemann="Rusanov",
            mhd_timestepper=integrator,
            hall=hall,
            eta=eta,
            nu=nu,
            hyper_mode=hyper_mode,
            gamma=GAMMA,
            max_mhd_level=max_mhd_level,
            time_step=time_step or {"mode": "adaptive", "cfl": CFL},
            final_time=100.0,
            cells=(20, 10),
            dl=dl,
            **kwargs,
        )

    def uniform_model(self, rho0, pressure=None):
        def const(value):
            return lambda x, y: value + 0.0 * x

        ph.MHDModel(
            density=const(rho0),
            vx=const(V[0]),
            vy=const(V[1]),
            vz=const(V[2]),
            bx=const(B[0]),
            by=const(B[1]),
            bz=const(B[2]),
            p=pressure if pressure is not None else const(P),
        )


@ddt
class AdaptiveStableDtTest(AdaptiveDtCase):
    @data(
        (False, (0.3, 0.2), 1.0, 0.0, 0.0, "spatial", "TVDRK3", None, None),
        (True, (10.0, 5.0), 1.0, 0.0, 0.0, "spatial", "TVDRK3", None, None),
        (True, (0.05, 0.1), 1.0, 0.0, 0.0, "spatial", "TVDRK3", None, None),
        (True, (0.05, 0.1), 0.25, 0.0, 0.0, "spatial", "TVDRK3", None, None),
        (True, (0.05, 0.1), 1.0, 0.0, 0.0, "spatial", "SSPRK4_5", None, None),
        (False, (0.3, 0.2), 1.0, 0.0, 0.0, "spatial", "TVDRK3", 0.9, None),
        (True, (10.0, 5.0), 1.0, 0.0, 0.0, "spatial", "TVDRK3", 0.9, None),
        (True, (0.05, 0.1), 0.25, 0.0, 0.0, "spatial", "TVDRK3", 0.2, None),
        (False, (0.3, 0.2), 1.0, 0.1, 0.0, "spatial", "TVDRK3", None, None),
        (False, (0.3, 0.2), 1.0, 0.1, 0.0, "spatial", "TVDRK3", None, 0.2),
        (True, (0.05, 0.1), 1.0, 0.01, 0.0, "spatial", "TVDRK3", 0.9, 0.2),
        (True, (0.05, 0.1), 1.0, 0.0, 0.02, "spatial", "TVDRK3", None, None),
        (True, (0.05, 0.1), 1.0, 0.0, 0.02, "spatial", "SSPRK4_5", None, 0.3),
        (True, (0.05, 0.1), 1.0, 0.0, 1e-4, "constant", "TVDRK3", None, None),
    )
    @unpack
    def test_uniform_state_dt(
        self, hall, dl, rho0, eta, nu, hyper_mode, integrator, f_whistler, f_diffusive
    ):
        time_step = {"mode": "adaptive", "cfl": CFL}
        if f_whistler is not None:
            time_step["cfl_whistler"] = f_whistler
        if f_diffusive is not None:
            time_step["cfl_diffusive"] = f_diffusive
        sim = self.uniform_simulation(
            hall,
            dl,
            time_step=time_step,
            eta=eta,
            nu=nu,
            hyper_mode=hyper_mode,
            integrator=integrator,
        )
        self.uniform_model(rho0)
        self.simulator = Simulator(sim).initialize()
        dt = self.simulator.timeStep()
        expected = expected_dt(
            hall,
            dl,
            rho0,
            eta,
            nu,
            hyper_mode,
            integrator,
            CFL,
            f_whistler or CFL,
            f_diffusive or CFL,
        )
        self.assertAlmostEqual(dt / expected, 1.0, delta=1e-12)


class HallCutoffStableDtTest(AdaptiveDtCase):
    dl = (0.05, 0.1)
    center = (0.5, 0.5)

    def cutoff_dt(self, hall_cutoff):
        sim = self.uniform_simulation(
            True,
            self.dl,
            inner_boundary={
                "name": "body",
                "shape": "sphere",
                "center": self.center,
                "radius": 0.2,
                "condition_type": "fixed-state",
                "density": 1.0,
                "pressure": P,
                "hall_cutoff": hall_cutoff,
            },
        )

        def const(value):
            return lambda x, y: value + 0.0 * x

        ph.MHDModel(
            density=const(1.0),
            vx=const(0.0),
            vy=const(0.0),
            vz=const(0.0),
            bx=const(B[0]),
            by=const(B[1]),
            bz=const(B[2]),
            p=const(P),
        )
        self.simulator = Simulator(sim).initialize()
        return self.simulator.timeStep()

    def expected(self, hall, whistler_factor=1.0):
        return expected_dt(
            hall,
            self.dl,
            1.0,
            0.0,
            0.0,
            "spatial",
            "TVDRK3",
            CFL,
            CFL,
            CFL,
            whistler_factor=whistler_factor,
            v=(0.0, 0.0, 0.0),
        )

    def test_cutoff_covering_domain_gives_hall_off_dt(self):
        dt = self.cutoff_dt({"radius": 1e3})
        self.assertAlmostEqual(dt / self.expected(False), 1.0, delta=1e-12)

    def test_cutoff_inside_body_keeps_hall_dt(self):
        dt = self.cutoff_dt({"radius": 0.05, "taper": 0.0})
        self.assertAlmostEqual(dt / self.expected(True), 1.0, delta=1e-12)

    def test_cutoff_scales_whistler_rate(self):
        h = 0.5 * np.sqrt(sum(dx * dx for dx in self.dl))
        r_far = np.hypot(self.center[0] - 0.025, self.center[1] - 0.05)
        dt = self.cutoff_dt({"radius": r_far + h - 0.5, "taper": 1.0})
        self.assertAlmostEqual(
            dt / self.expected(True, whistler_factor=0.5), 1.0, delta=1e-12
        )


class HallCutoffAdvanceTest(AdaptiveDtCase):
    cells = (20, 20)
    dl = (0.1, 0.1)
    dt = 1e-3

    def advance_once(self, name, hall, hall_cutoff=None):
        diag_dir = f"phare_outputs/hall_cutoff_advance/{name}"
        self.register_diag_dir_for_cleanup(diag_dir)
        body = {
            "name": "body",
            "shape": "sphere",
            "center": (1.0, 1.0),
            "radius": 0.25,
            "condition_type": "fixed-state",
            "density": 1.0,
            "pressure": P,
        }
        if hall_cutoff is not None:
            body["hall_cutoff"] = hall_cutoff
        ph.global_vars.sim = None
        sim = ph.Simulation(
            interp_order=None,
            model_options=["MHDModel"],
            reconstruction=RECONSTRUCTION,
            limiter="None",
            riemann="Rusanov",
            mhd_timestepper="TVDRK3",
            hall=hall,
            eta=0.0,
            nu=0.0,
            gamma=GAMMA,
            max_mhd_level=1,
            time_step=self.dt,
            time_step_nbr=1,
            cells=self.cells,
            dl=self.dl,
            inner_boundary=body,
            diag_options={
                "format": "phareh5",
                "options": {"dir": diag_dir, "mode": "overwrite"},
            },
        )
        length = self.cells[0] * self.dl[0]

        def wave(amplitude, kx, ky, phase=0.0):
            def fn(x, y):
                return amplitude * np.cos(
                    2 * np.pi * (kx * x + ky * y) / length + phase
                )

            return fn

        def plus(value, fn):
            return lambda x, y: value + fn(x, y)

        ph.MHDModel(
            density=plus(1.0, wave(0.2, 1, 1)),
            vx=wave(0.05, 0, 1),
            vy=wave(0.05, 1, 0),
            vz=wave(0.0, 0, 0),
            bx=plus(B[0], wave(0.1, 0, 1, 0.3)),
            by=plus(B[1], wave(0.1, 1, 0, 0.7)),
            bz=plus(B[2], wave(0.1, 1, 1, 1.1)),
            p=plus(P, wave(0.0, 0, 0)),
        )
        timestamps = [self.dt]
        ph.ElectromagDiagnostics(quantity="B", write_timestamps=timestamps)
        for quantity in ("rho", "Etot1"):
            ph.MHDDiagnostics(quantity=quantity, write_timestamps=timestamps)
        self.simulator = Simulator(sim).run()
        self.simulator.reset()
        self.simulator = None
        ph.global_vars.sim = None
        return self.level0(diag_dir)

    @staticmethod
    def level0(diag_dir):
        from pyphare.pharesee.hierarchy import hierarchy_from

        out = {}
        for h5 in sorted(glob.glob(f"{diag_dir}/*.h5")):
            hier = hierarchy_from(h5_filename=h5)
            time = hier.times()[-1]
            for patch in hier.level(0, time).patches:
                for name, pd in patch.patch_datas.items():
                    out[(name, tuple(patch.box.lower))] = pd.dataset[:].copy()
        return out

    def max_difference(self, a, b):
        self.assertEqual(sorted(a), sorted(b))
        self.assertTrue(a)
        difference = 0.0
        for key, values in a.items():
            self.assertTrue(np.all(np.isfinite(values)), key)
            scale = max(1.0, float(np.max(np.abs(values))))
            difference = max(difference, float(np.max(np.abs(values - b[key]))) / scale)
        return difference

    def test_cutoff_covering_domain_advances_like_hall_off(self):
        hall_off = self.advance_once("hall_off", False)
        cut = self.advance_once("hall_cut", True, {"radius": 1e3})
        self.assertLess(self.max_difference(hall_off, cut), 1e-14)

    def test_hall_without_cutoff_differs_from_hall_off(self):
        hall_off = self.advance_once("hall_off_control", False)
        hall_on = self.advance_once("hall_on", True)
        self.assertGreater(self.max_difference(hall_off, hall_on), 1e-8)


if __name__ == "__main__":
    startMPI()
    unittest.main()
