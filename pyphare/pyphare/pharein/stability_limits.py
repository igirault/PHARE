INTEGRATORS = ("Euler", "TVDRK2", "TVDRK3", "SSPRK4_5")

_HYPERBOLIC_POYNTING_FROM_CT = {
    "Constant": (1.00, 1.00, 1.25, 1.80),
    "Linear": (None, 1.00, 1.17, 1.73),
    "WENO3": (None, 0.873, 1.62, 2.10),
    "WENOZ": (None, None, 1.43, 1.98),
    "MP5": (None, None, 1.43, 1.98),
}

_HYPERBOLIC = {
    **_HYPERBOLIC_POYNTING_FROM_CT,
    "Constant": (0.89, 0.98, 1.23, 1.80),
    "Linear": (None, 0.97, 1.17, 1.73),
}

_WHISTLER = (None, None, 1.73, 3.27)
_DIFFUSIVE = (2.00, 2.00, 2.51, 5.33)
_HYPER_RESISTIVE = (2.00, 2.00, 2.51, 5.33)


def _integrator_index(integrator):
    if integrator not in INTEGRATORS:
        raise ValueError(
            f"Error: unknown time integrator {integrator!r}, expected one of {INTEGRATORS}"
        )
    return INTEGRATORS.index(integrator)


def hyperbolic_limit(reconstruction, integrator, poynting_flux_from_ct=False):
    table = _HYPERBOLIC_POYNTING_FROM_CT if poynting_flux_from_ct else _HYPERBOLIC
    if reconstruction not in table:
        raise ValueError(
            f"Error: unknown reconstruction {reconstruction!r}, expected one of {tuple(table)}"
        )
    return table[reconstruction][_integrator_index(integrator)]


def whistler_limit(integrator):
    return _WHISTLER[_integrator_index(integrator)]


def diffusive_limit(integrator):
    return _DIFFUSIVE[_integrator_index(integrator)]


def hyper_resistive_limit(integrator):
    return _HYPER_RESISTIVE[_integrator_index(integrator)]
