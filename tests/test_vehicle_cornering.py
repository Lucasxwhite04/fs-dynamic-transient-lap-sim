import math

import pytest

from lapsim.vehicle.cornering import G, max_cornering_speed

FS_CAR = dict(mass=280.0, mu=1.5, air_density=1.225, frontal_area=1.1)


def test_no_aero_matches_simple_formula():
    v = max_cornering_speed(radius=10.0, cl=0.0, **FS_CAR)
    assert v == pytest.approx(math.sqrt(1.5 * G * 10.0))


def test_known_value_with_downforce():
    v = max_cornering_speed(radius=10.0, cl=3.0, **FS_CAR)
    assert v == pytest.approx(12.85, abs=0.01)


def test_downforce_increases_speed():
    v_no_aero = max_cornering_speed(radius=20.0, cl=0.0, **FS_CAR)
    v_aero = max_cornering_speed(radius=20.0, cl=3.0, **FS_CAR)
    assert v_aero > v_no_aero


def test_tighter_corner_is_slower():
    v_tight = max_cornering_speed(radius=10.0, cl=3.0, **FS_CAR)
    v_wide = max_cornering_speed(radius=50.0, cl=3.0, **FS_CAR)
    assert v_tight < v_wide


def test_large_radius_is_not_grip_limited():
    v = max_cornering_speed(radius=100.0, cl=3.0, **FS_CAR)
    assert v == math.inf


def test_zero_radius_raises():
    with pytest.raises(ValueError):
        max_cornering_speed(radius=0.0, cl=3.0, **FS_CAR)