import numbers

import numpy as np

from pyphare import cpp

from . import global_vars
from .boundary import SuperMagnetofastInflowBoundary
from .vector_potential import (
    magnetic_component,
    magnetic_model_dict,
    magnetic_non_periodic,
)


class MHDModel:
    """
    MHDModel sets up the MHD simulation type: the initial density, velocity,
    magnetic field and pressure profiles of the single MHD fluid.

    Used for an MHD simulation, i.e. one declared with
    ``Simulation(model_options=["MHDModel"], ...)``. For a Hybrid simulation
    (the default), use :class:`~pyphare.pharein.MaxwellianFluidModel` instead
    - PHARE runs either Hybrid or MHD, never both together in the same run.

    **Usage example:**

    .. code-block:: python

        ph.MHDModel(
            density=density,
            vx=vx, vy=vy, vz=vz,
            bx=bx, by=by, bz=bz,
            p=pressure,
        )

    **Parameters**:

        * **density** (*function or number*), default=1, mass density profile.
        * **vx**, **vy**, **vz** (*function or number*), default=(1, 0, 0), velocity profile, per direction.
        * **bx**, **by**, **bz** (*function or number*), default=(1, 0, 0), total magnetic field profile, per direction.
        * **b1x**, **b1y**, **b1z** (*function or number*), default=(0, 0, 0), magnetic field profile minus the external field
          (:class:`~pyphare.pharein.DipoleExternalField` or
          :class:`~pyphare.pharein.UserDefinedExternalField`), per direction. Exclusive with **bx**, **by**, **bz**.
        * **p** (*function or number*), default=1, thermal pressure profile.
        * **ax**, **ay**, **az** (*function or number*), default=None, vector potential profile, per direction.

    Each parameter is a function of the spatial coordinates (one argument per
    dimension: `f(x)`, `f(x, y)` or `f(x, y, z)`), or a plain number for a
    spatially uniform value.

    Giving any of ``ax, ay, az`` sets B to the discrete curl of A on the Yee grid,
    so that the initial div B is at round-off. Missing ``a*`` are 0. In this mode,
    ``bx, by`` (and ``bz`` in 3D) cannot be given; in 2D, ``bz`` may be given
    together with ``az``, not with ``ax`` or ``ay``. A is not supported in 1D. A
    need not be periodic, only its curl does (e.g. a Harris sheet Az).
    """

    def defaulter(self, input, value):
        if input is not None:
            if isinstance(input, numbers.Real):
                value = input
            elif not callable(input):
                raise TypeError(
                    f"model profile must be a number or a function, got {type(input).__name__}"
                )
            else:
                import inspect

                params = list(inspect.signature(input).parameters.values())
                assert len(params)
                param_per_dim = len(params) == self.dim
                has_vargs = params[0].kind == inspect.Parameter.VAR_POSITIONAL
                assert param_per_dim or has_vargs
                return input
        if self.dim == 1:
            return lambda x: value + x * 0
        if self.dim == 2:
            return lambda x, y: value
        if self.dim == 3:
            return lambda x, y, z: value

    def __init__(
        self,
        density=None,
        vx=None,
        vy=None,
        vz=None,
        bx=None,
        by=None,
        bz=None,
        p=None,
        ax=None,
        ay=None,
        az=None,
        b1x=None,
        b1y=None,
        b1z=None,
    ):
        if global_vars.sim is None:
            raise RuntimeError("A simulation must be declared before a model")

        if global_vars.sim.model is not None:
            raise RuntimeError("A model is already created")

        self.dim = global_vars.sim.ndim

        density = self.defaulter(density, 1.0)
        vx = self.defaulter(vx, 1.0)
        vy = self.defaulter(vy, 0.0)
        vz = self.defaulter(vz, 0.0)
        p = self.defaulter(p, 1.0)

        b1_given = any(b is not None for b in (b1x, b1y, b1z))
        if b1_given and any(b is not None for b in (bx, by, bz)):
            raise ValueError(
                "MHDModel: provide either (bx, by, bz) or (b1x, b1y, b1z), not both"
            )

        if b1_given and any(a is not None for a in (ax, ay, az)):
            raise ValueError(
                "MHDModel: (b1x, b1y, b1z) cannot be given with a vector potential "
                "(ax, ay, az), which gives the total magnetic field"
            )

        if b1_given:
            bx = self.defaulter(b1x, 0.0)
            by = self.defaulter(b1y, 0.0)
            bz = self.defaulter(b1z, 0.0)

        self.model_dict = {}

        self.model_dict.update(
            {
                "density": density,
                "vx": vx,
                "vy": vy,
                "vz": vz,
                "p": p,
                "b_is_total": not b1_given,
            }
        )
        self.model_dict.update(
            magnetic_model_dict(self.dim, self.defaulter, bx, by, bz, ax, ay, az)
        )

        should_validate = not any(
            [global_vars.sim.dry_run, global_vars.sim.is_from_restart()]
        )
        self.validated = should_validate and self.validate(global_vars.sim)

        self.validate_inflow_normal_b(global_vars.sim)

        global_vars.sim.set_model(self)

    def validate(self, sim, atol=1e-15):
        """A mode only: periodicity of the curl of A and of the B components given
        directly (2D ``bz``)"""
        if "vector_potential" not in self.model_dict:
            return False

        not_periodic = magnetic_non_periodic(sim, self.model_dict, atol)
        if not_periodic:
            cpp.print_rank0(
                "Warning: Simulation is periodic but some functions are not : ",
                not_periodic,
            )
            if sim.strict:
                raise RuntimeError("Simulation is not periodic")
        return True

    def validate_inflow_normal_b(self, sim, rtol=1e-6):
        if not self.model_dict["b_is_total"] and sim.external_field is not None:
            return

        domain = sim.simulation_domain()
        for location, bc in sim.domain_boundaries.items():
            if not isinstance(bc, SuperMagnetofastInflowBoundary):
                continue

            normal = "xyz".index(location[0])
            face = 0.0 if location[1:] == "lower" else domain[normal]
            axes = [
                (
                    np.array([face])
                    if idir == normal
                    else (np.arange(sim.cells[idir]) + 0.5) * sim.dl[idir]
                )
                for idir in range(sim.ndim)
            ]
            coords = [c.ravel() for c in np.meshgrid(*axes, indexing="ij")]
            bn = np.broadcast_to(
                np.asarray(
                    magnetic_component(sim.ndim, sim.dl, self.model_dict, normal)(
                        *coords
                    ),
                    dtype=float,
                ),
                coords[0].shape,
            )

            expected = bc.B[normal]
            scale = np.linalg.norm(bc.B) or 1.0
            deviation = np.abs(bn - expected)
            if not np.all(deviation <= rtol * scale):
                raise ValueError(
                    f"the initial {'xyz'[normal]} magnetic field on the inflow boundary "
                    f"'{location}' must equal the boundary value B[{normal}]={expected}, since "
                    f"the normal magnetic field stays at its initial value on an inflow face; "
                    f"max deviation {np.max(deviation)}"
                )
