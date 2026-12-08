import math

import pytest

from lapsim.powertrain.differential import max_drive_force
from lapsim.powertrain.gearbox import Powertrain

# Made-up but plausible single-cylinder-ish engine for testing only
PT = Powertrain(
    rpms=(3000, 5000, 7000, 9000, 11000),
    torques=(25, 32, 38, 36, 30),
    ratios=(30.0, 22.0, 17.0, 14.0, 12.0),
    efficiency=0.9,
    rpm_min=3500,
    rpm_max=11500,
    launch_rpm=6000,
)
R = 0.2032


# --- regression: values from the original tractiveForce ---------------------

@pytest.mark.parametrize(
    "speed, min_gear, force, gear",
    [
        (0.0, 1, 4650.59, 1),    # launch
        (3.0, 1, 3893.65, 1),
        (5.0, 3, 2144.48, 3),    # min_gear respected
        (12.0, 1, 2578.06, 3),
        (18.0, 1, 1729.89, 5),
        (40.0, 1, 0.0, 1),       # above rev limit in every gear
    ],
)
def test_matches_original_tractive_force(speed, min_gear, force, gear):
    state = PT.drive(speed, R, min_gear)
    assert state.force == pytest.approx(force, abs=0.01)
    assert state.gear == gear


# --- behaviour ----------------------------------------------------------------

def test_launch_uses_launch_rpm():
    state = PT.drive(0.0, R)
    assert state.engine_rpm == 6000
    assert state.force == pytest.approx(
        PT.engine_torque(6000) * 30.0 * 0.9 / R
    )


def test_clutch_limit_caps_launch_torque():
    limited = Powertrain(**{**PT.__dict__, "clutch_torque_limit": 30.0})
    assert limited.drive(0.5, R).engine_torque == 30.0


def test_force_equals_torque_times_ratio():
    s = PT.drive(12.0, R)
    ratio = PT.ratios[s.gear - 1]
    assert s.force == pytest.approx(s.engine_torque * ratio * 0.9 / R)


def test_no_usable_gear_gives_nan_rpm():
    assert math.isnan(PT.drive(40.0, R).engine_rpm)


def test_mismatched_torque_curve_rejected():
    with pytest.raises(ValueError):
        Powertrain((3000, 5000), (25,), (30.0,), 0.9, 3500, 11500, 6000)


# --- differential -------------------------------------------------------------

@pytest.mark.parametrize(
    "diff_type, expected",
    [("open", 400.0), ("lsd", 800.0), ("locked", 1200.0)],
)
def test_differential(diff_type, expected):
    assert max_drive_force(1000.0, 200.0, diff_type, tbr=3.0) == expected


def test_lsd_with_similar_grip_acts_locked():
    assert max_drive_force(1000.0, 600.0, "lsd", tbr=3.0) == 1600.0


def test_unknown_diff_rejected():
    with pytest.raises(ValueError):
        max_drive_force(1000.0, 600.0, "spool")