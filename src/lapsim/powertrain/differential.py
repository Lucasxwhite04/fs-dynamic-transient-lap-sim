"""Differential: how much of the two rear tyres' grip can be used for drive.

Ported from differentialForce in the QSS functions.py (QSS-style capacity
model). A transient torque-split model will be added with the two-track car.
"""

DIFF_TYPES = ("open", "lsd", "locked", "spool")   # "spool" = same as "locked"


def max_drive_force(
    capacity_left: float, capacity_right: float, diff_type: str, tbr: float = 3.0
) -> float:
    """Return the total drive force [N] the axle can deliver.

    Args:
        capacity_left, capacity_right: Grip-limited force each rear tyre can take [N].
        diff_type: "open" (equal torque), "lsd" (torque-biasing),
            "locked" or "spool" (both wheels at the same speed).
        tbr: Torque bias ratio for "lsd": max torque ratio, high side / low side.
    """
    if capacity_left < 0 or capacity_right < 0:
        raise ValueError("tyre capacities must not be negative")
    if tbr < 1:
        raise ValueError("tbr must be at least 1 (1 = open diff)")

    low = min(capacity_left, capacity_right)
    total = capacity_left + capacity_right

    if diff_type == "open":
        return 2 * low                    # both sides limited to the weaker tyre
    if diff_type == "lsd":
        return min(total, (1 + tbr) * low)
    if diff_type in ("locked", "spool"):
        return total
    raise ValueError(f"unknown diff_type {diff_type!r}, expected one of {DIFF_TYPES}")


def tbr_from_locking(locking: float) -> float:
    """Torque bias ratio equivalent to a clutch-pack LSD locking fraction.

    A ramp LSD with locking fraction L (0.5 = "50 % lock") allows
    T_high - T_low <= L * (T_high + T_low), which rearranges to
    T_high / T_low <= (1 + L) / (1 - L). Preload is ignored.
    """
    if not 0 <= locking < 1:
        raise ValueError("locking must be in [0, 1)")
    return (1 + locking) / (1 - locking)