"""Constant-coefficient aerodynamic model.

Downforce and drag are proportional to speed squared, using fixed CL and CD
"""

def downforce(speed: float, air_density:float, frontal_area: float, cl: float) ->float: # Specifies the expected return type of the function as a type hint.
    """Return total aerodynamic downforce [N].

    Downforce = 0.5 * rho * v^2 * A * CL

    Args:
        speed: Vehicle speed [m/s].
        air_density: Air density [kg/m^3].
        frontal_area: Reference area [m^2].
        cl: Downforce coefficient (positive = downforce) [-].
    """
    return 0.5 * air_density * speed**2 * frontal_area * cl


def drag(speed: float, air_density: float, frontal_area: float, cd: float) -> float:
    """Return total aerodynamic drag [N].

    Drag = 0.5 * rho * v^2 * A * CD

    Args:
        speed: Vehicle speed [m/s].
        air_density: Air density [kg/m^3].
        frontal_area: Reference area [m^2].
        cd: Drag coefficient [-].
    """
    return 0.5 * air_density * speed**2 * frontal_area * cd



