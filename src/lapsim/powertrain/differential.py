"""Differential: how much of the two rear tyres' grip can be used for drive.

Ported from differentialForce in the QSS functions.py (QSS-style capacity
model). A transient torque-split model will be added with the two-track car.
"""

DIFF_TYPES = ("open", "lsd", "locked")


def max_drive_force(
    capacity_left: float, capacity_right: float, diff_type: str, tbr: float = 3.0
) -> float:
    """Return the total drive force [N] the axle can deliver.

    Args:
        capacity_left, capacity_right: Grip-limited force each rear tyre can take [N].
        diff_type: "open" (equal torque), "lsd" (torque-biasing) or "locked".
        tbr: Torque bias ratio for "lsd": max torque ratio, high side / low side.
    """
    low = min(capacity_left, capacity_right)
    total = capacity_left + capacity_right

    if diff_type == "open":
        return 2 * low                    # both sides limited to the weaker tyre
    if diff_type == "lsd":
        return min(total, (1 + tbr) * low)
    if diff_type == "locked":
        return total
    raise ValueError(f"unknown diff_type {diff_type!r}, expected one of {DIFF_TYPES}")