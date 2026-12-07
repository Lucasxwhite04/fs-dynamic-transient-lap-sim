"""Simple friction-coefficient tyre model."""


def max_grip(normal_load: float, mu: float) -> float:
    """Return maximum tyre force [N].

    F_max = mu * Fz

    Args:
        normal_load: Vertical load on the tyre(s) [N].
        mu: Friction coefficient [-].
    """
    return mu * normal_load