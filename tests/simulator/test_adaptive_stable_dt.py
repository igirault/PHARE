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
        cells=(20, 10),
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
            cells=cells,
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


def ib_statuses(cells, dl, center, radius, nghosts=2):
    dl = np.asarray(dl, dtype=float)
    eps = 1e-6 * dl.min()
    nodes = [np.arange(n + 1) * dx - c for n, dx, c in zip(cells, dl, center)]
    xn, yn = np.meshgrid(*nodes, indexing="ij")
    phi = np.hypot(xn, yn) - radius
    corners = np.stack([phi[:-1, :-1], phi[1:, :-1], phi[:-1, 1:], phi[1:, 1:]])
    centres = [(np.arange(n) + 0.5) * dx - c for n, dx, c in zip(cells, dl, center)]
    xc, yc = np.meshgrid(*centres, indexing="ij")
    status = np.where(np.hypot(xc, yc) - radius < -eps, 3, 0)
    cut = (corners.min(axis=0) <= eps) & (corners.max(axis=0) >= -eps)
    status[cut] = 1
    front = cut
    for _ in range(nghosts):
        near = np.zeros_like(front)
        near[1:] |= front[:-1]
        near[:-1] |= front[1:]
        near[:, 1:] |= front[:, :-1]
        near[:, :-1] |= front[:, 1:]
        front = near & (status == 3)
        status[front] = 2
    return status


def face_neighbours(status, axis):
    lower = np.full(status.shape, -1)
    upper = np.full(status.shape, -1)
    if axis == 0:
        lower[1:] = status[:-1]
        upper[:-1] = status[1:]
    else:
        lower[:, 1:] = status[:, :-1]
        upper[:, :-1] = status[:, 1:]
    return lower, upper


def deep_ghost_mask(status):
    evolved_neighbour = np.zeros(status.shape, dtype=bool)
    for axis in range(2):
        for neighbour in face_neighbours(status, axis):
            evolved_neighbour |= (neighbour == 0) | (neighbour == 1)
    return (status == 2) & ~evolved_neighbour


def cell_values_on(mask, dl, value, default):
    def fn(x, y):
        i = np.clip(np.floor(x / dl[0]).astype(int), 0, mask.shape[0] - 1)
        j = np.clip(np.floor(y / dl[1]).astype(int), 0, mask.shape[1] - 1)
        return np.where(mask[i, j], value, default)

    return fn


def dipole_b0(cells, dl, center, moment, radius):
    nodes = [np.arange(n + 1) * dx - c for n, dx, c in zip(cells, dl, center)]
    rx, ry = np.meshgrid(*nodes, indexing="ij")
    r2 = np.maximum(rx * rx + ry * ry, radius * radius)
    az = (moment[0] * ry - moment[1] * rx) / r2 / (2.0 * np.pi)
    bx = (az[:, 1:] - az[:, :-1]) / dl[1]
    by = -(az[1:, :] - az[:-1, :]) / dl[0]
    return bx, by


def b0_at_centre(b0, i, j):
    bx, by = b0
    return np.array(
        [0.5 * (bx[i, j] + bx[i + 1, j]), 0.5 * (by[i, j] + by[i, j + 1]), 0.0]
    )


def b0_at_face(b0, axis, i, j):
    bx, by = b0
    if axis == 0:
        return np.array(
            [
                bx[i, j],
                0.25 * (by[i - 1, j] + by[i, j] + by[i - 1, j + 1] + by[i, j + 1]),
                0.0,
            ]
        )
    return np.array(
        [
            0.25 * (bx[i, j - 1] + bx[i + 1, j - 1] + bx[i, j] + bx[i + 1, j]),
            by[i, j],
            0.0,
        ]
    )


def expected_ib_dt(
    status, dl, rho, rho_in, hall, whistler_factor=1.0, b0=None, bz=None
):
    c_h = CFL * hyperbolic_limit(RECONSTRUCTION, "TVDRK3")
    c_w = CFL * (whistler_limit("TVDRK3") or 1.0)

    def rates(axis, density, b):
        b2 = float(np.dot(b, b))
        k = 2.0 / dl[axis]
        hyperbolic = fast_magnetosonic(GAMMA, density, b[axis], b2, P) / (
            c_h * dl[axis]
        )
        whistler_rate = k * (whistler(k, density, b2) - np.sqrt(b2 / density)) / c_w
        return np.array([hyperbolic, whistler_rate if hall else 0.0])

    def b0_jump(axis, face, cell):
        if not b0:
            return 0.0
        return b0_at_face(b0, axis, *face) - b0_at_centre(b0, *cell)

    def total_b(cell):
        b = np.array(B)
        if bz is not None:
            b[2] = bz[cell]
        return b

    def factor(cell):
        return whistler_factor(*cell) if callable(whistler_factor) else whistler_factor

    best = 0.0
    for i, j in zip(*np.nonzero((status == 0) | (status == 1))):
        rate = 0.0
        for axis in range(2):
            speed = rates(axis, rho, total_b((i, j)))
            for side in (0, 1):
                n = [i, j]
                n[axis] += 1 if side else -1
                inside = all(0 <= c < m for c, m in zip(n, status.shape))
                if not inside or status[n[0], n[1]] != 2:
                    continue
                face = (n[0], n[1]) if side else (i, j)
                ghost = total_b(tuple(n)) + b0_jump(axis, face, n)
                evolved = total_b((i, j)) + b0_jump(axis, face, (i, j))
                speed = np.maximum(speed, rates(axis, rho_in, ghost))
                speed = np.maximum(speed, rates(axis, rho, evolved))
            rate += speed[0] + factor((i, j)) * speed[1]
        best = max(best, rate)
    return 1.0 / best


def uniform_bz(x, y):
    return B[2] + 0.0 * x


class InnerBoundaryStableDtTest(AdaptiveDtCase):
    cells = (20, 20)
    dl = (0.05, 0.05)
    center = (0.5, 0.5)
    radius = 0.3

    def ib_dt(
        self, rho_in, bz, hall=False, hall_cutoff=None, dipole=None, **sim_kwargs
    ):
        body = {
            "name": "body",
            "shape": "sphere",
            "center": self.center,
            "radius": self.radius,
            "condition_type": "fixed-state",
            "density": rho_in,
            "pressure": P,
        }
        if hall_cutoff is not None:
            body["hall_cutoff"] = hall_cutoff
        sim = self.uniform_simulation(
            hall, self.dl, cells=self.cells, inner_boundary=body, **sim_kwargs
        )

        if dipole is not None:
            ph.DipoleExternalField(position=self.center, **dipole)

        def const(value):
            return lambda x, y: value + 0.0 * x

        ph.MHDModel(
            density=const(1.0),
            vx=const(0.0),
            vy=const(0.0),
            vz=const(0.0),
            bx=const(B[0]),
            by=const(B[1]),
            bz=bz,
            p=const(P),
        )
        self.simulator = Simulator(sim).initialize()
        return self.simulator.timeStep()

    def test_deep_ghost_cells_do_not_set_dt(self):
        status = ib_statuses(self.cells, self.dl, self.center, self.radius)
        deep = deep_ghost_mask(status)
        self.assertTrue(deep.any())
        dt = self.ib_dt(1.0, bz=cell_values_on(deep, self.dl, 20.0, B[2]))
        expected = expected_dt(
            False,
            self.dl,
            1.0,
            0.0,
            0.0,
            "spatial",
            "TVDRK3",
            CFL,
            CFL,
            CFL,
            v=(0.0, 0.0, 0.0),
        )
        self.assertAlmostEqual(dt / expected, 1.0, delta=1e-12)

    def statuses(self):
        return ib_statuses(self.cells, self.dl, self.center, self.radius)

    def test_ghost_side_face_speed_bounds_dt(self):
        dt = self.ib_dt(0.01, bz=uniform_bz)
        expected = expected_ib_dt(self.statuses(), self.dl, 1.0, 0.01, False)
        self.assertAlmostEqual(dt / expected, 1.0, delta=1e-12)

    def test_ghost_side_whistler_bounds_dt(self):
        dt = self.ib_dt(0.01, bz=uniform_bz, hall=True)
        expected = expected_ib_dt(self.statuses(), self.dl, 1.0, 0.01, True)
        self.assertAlmostEqual(dt / expected, 1.0, delta=1e-12)

    def test_hall_cutoff_zeroes_band_whistler(self):
        dt = self.ib_dt(0.01, bz=uniform_bz, hall=True, hall_cutoff={"radius": 1e3})
        expected = expected_ib_dt(
            self.statuses(), self.dl, 1.0, 0.01, True, whistler_factor=0.0
        )
        self.assertAlmostEqual(dt / expected, 1.0, delta=1e-12)

    def test_face_term_on_anisotropic_mesh_and_patches(self):
        self.cells = (25, 20)
        self.dl = (0.04, 0.05)
        dt = self.ib_dt(
            0.01, bz=uniform_bz, largest_patch_size=10, smallest_patch_size=5
        )
        expected = expected_ib_dt(self.statuses(), self.dl, 1.0, 0.01, False)
        self.assertAlmostEqual(dt / expected, 1.0, delta=1e-12)

    def test_band_face_across_a_patch_border(self):
        self.cells = (30, 20)
        self.center = (0.78, 0.5)
        status = self.statuses()
        ghost, evolved = (10, 9), (9, 9)
        self.assertEqual(status[ghost], 2)
        self.assertIn(status[evolved], (0, 1))
        others = [
            (ghost[0] + di, ghost[1] + dj)
            for di, dj in ((1, 0), (0, -1), (0, 1))
            if status[ghost[0] + di, ghost[1] + dj] in (0, 1)
        ]
        self.assertEqual(others, [])
        spike = np.zeros(status.shape, dtype=bool)
        spike[ghost] = True
        bz = np.where(spike, 5.0, B[2])
        dt = self.ib_dt(
            0.01,
            bz=cell_values_on(spike, self.dl, 5.0, B[2]),
            largest_patch_size=10,
            smallest_patch_size=10,
        )
        expected = expected_ib_dt(status, self.dl, 1.0, 0.01, False, bz=bz)
        uniform = expected_ib_dt(status, self.dl, 1.0, 0.01, False)
        self.assertLess(expected, uniform)
        self.assertAlmostEqual(dt / expected, 1.0, delta=1e-12)

    def test_hall_cutoff_taper_across_the_band(self):
        cutoff = {"radius": 0.3, "taper": 0.2}
        outward = 0.5 * np.hypot(*self.dl)

        def factor(i, j):
            x = (i + 0.5) * self.dl[0] - self.center[0]
            y = (j + 0.5) * self.dl[1] - self.center[1]
            r = np.hypot(x, y) + outward
            return np.clip((r - cutoff["radius"]) / cutoff["taper"], 0.0, 1.0)

        status = self.statuses()
        touches = np.zeros(status.shape, dtype=bool)
        for axis in range(2):
            for neighbour in face_neighbours(status, axis):
                touches |= neighbour == 2
        band = [
            factor(i, j)
            for i, j in zip(*np.nonzero(((status == 0) | (status == 1)) & touches))
        ]
        self.assertTrue(any(0.0 < f < 1.0 for f in band))
        dt = self.ib_dt(0.01, bz=uniform_bz, hall=True, hall_cutoff=cutoff)
        expected = expected_ib_dt(
            status, self.dl, 1.0, 0.01, True, whistler_factor=factor
        )
        self.assertAlmostEqual(dt / expected, 1.0, delta=1e-12)

    dipole_moment = (0.0, 2.0)
    dipole_radius = 0.05

    @property
    def dipole(self):
        return {"moment": self.dipole_moment, "radius": self.dipole_radius}

    def far_dipole(self):
        self.cells = (40, 40)
        self.center = (1.0, 1.0)

    def dipole_expected(self, rho_in):
        b0 = dipole_b0(self.cells, self.dl, self.center, **self.dipole)
        return expected_ib_dt(self.statuses(), self.dl, 1.0, rho_in, False, b0=b0)

    def test_ghost_side_uses_b0_at_the_face(self):
        self.far_dipole()
        dt = self.ib_dt(0.01, bz=uniform_bz, dipole=self.dipole)
        self.assertAlmostEqual(dt / self.dipole_expected(0.01), 1.0, delta=1e-12)

    def test_evolved_side_uses_b0_at_the_face(self):
        self.far_dipole()
        dt = self.ib_dt(100.0, bz=uniform_bz, dipole=self.dipole)
        self.assertAlmostEqual(dt / self.dipole_expected(100.0), 1.0, delta=1e-12)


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
