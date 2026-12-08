"""Steady-state cornering limits for a point-mass vehicle."""

import math

G = 9.81  # gravitational acceleration [m/s^2]


def max_cornering_speed(
    radius: float,
    mass: float,
    mu: float,
    air_density: float,
    frontal_area: float,
    cl: float,
) -> float:
    """Return maximum steady-state cornering speed [m/s].

    Balances required centripetal force against available tyre grip:
        m * v^2 / R = mu * (m * g + 0.5 * rho * v^2 * A * CL)

    Solved for v:
        v^2 = mu * m * g / (m / R - mu * 0.5 * rho * A * CL)

    Args:
        radius: Corner radius [m]. Must be positive.
        mass: Vehicle mass including driver [kg].
        mu: Tyre friction coefficient [-].
        air_density: Air density [kg/m^3].
        frontal_area: Reference area [m^2].
        cl: Downforce coefficient [-].

    Returns:
        Maximum speed [m/s], or math.inf if downforce grows faster than
        the grip needed, so the corner is never grip-limited.
    """
    if radius <= 0:
        raise ValueError("radius must be positive")

    aero_grip_term = mu * 0.5 * air_density * frontal_area * cl
    denominator = mass / radius - aero_grip_term

    if denominator <= 0:
        return math.inf

    return math.sqrt(mu * mass * G / denominator)