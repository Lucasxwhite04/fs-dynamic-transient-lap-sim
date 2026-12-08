import math
from dataclasses import replace

import pytest

from lapsim.powertrain.differential import max_drive_force, tbr_from_locking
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
        (3.0, 1, 4650.59, 1),    # still slipping: 4229 rpm < launch 6000
        (5.0, 3, 2144.48, 3),    # min_gear respected
        (12.0, 1, 2578.06, 3),
        (18.0, 1, 1729.89, 5),
        (40.0, 1, 0.0, 5),       # above rev limit: on the limiter in top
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
    limited = replace(PT, clutch_torque_limit=30.0)
    assert limited.drive(0.5, R).engine_torque == 30.0


def test_force_equals_torque_times_ratio():
    s = PT.drive(12.0, R)
    ratio = PT.ratios[s.gear - 1]
    assert s.force == pytest.approx(s.engine_torque * ratio * 0.9 / R)


def test_above_top_speed_sits_on_limiter():
    state = PT.drive(40.0, R)
    assert (state.force, state.gear, state.engine_rpm) == (0.0, 5, 11500)


def test_launch_hands_over_without_a_jump():
    # first-gear speed where the engine reaches launch_rpm
    v_lock = 6000 / 30.0 * 2 * math.pi / 60 * R
    below = PT.drive(v_lock - 1e-6, R).force
    above = PT.drive(v_lock + 1e-6, R).force
    assert above == pytest.approx(below, rel=1e-4)


def test_equivalent_mass():
    pt = replace(PT, engine_inertia=0.005)
    assert pt.equivalent_mass(1, R) == pytest.approx(0.005 * 30.0**2 / R**2)


@pytest.mark.parametrize(
    "change",
    [
        {"rpms": (3000, 7000, 5000, 9000, 11000)},   # not increasing
        {"ratios": (30.0, 32.0, 17.0, 14.0, 12.0)},  # 2nd longer than 1st
        {"launch_rpm": 2000},                        # below rpm_min
    ],
)
def test_bad_inputs_rejected(change):
    with pytest.raises(ValueError):
        replace(PT, **change)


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


def test_spool_same_as_locked():
    assert max_drive_force(1000.0, 200.0, "spool") == 1200.0


def test_tbr_one_acts_open():
    assert max_drive_force(1000.0, 200.0, "lsd", tbr=1.0) == 400.0


def test_unknown_diff_rejected():
    with pytest.raises(ValueError):
        max_drive_force(1000.0, 600.0, "torsen")


@pytest.mark.parametrize(
    "left, right, tbr",
    [(-1.0, 600.0, 3.0), (1000.0, -1.0, 3.0), (1000.0, 600.0, 0.5)],
)
def test_bad_diff_inputs_rejected(left, right, tbr):
    with pytest.raises(ValueError):
        max_drive_force(left, right, "lsd", tbr=tbr)


@pytest.mark.parametrize(
    "locking, tbr",
    [(0.0, 1.0), (0.5, 3.0), (0.6, 4.0)],
)
def test_tbr_from_locking(locking, tbr):
    assert tbr_from_locking(locking) == pytest.approx(tbr)