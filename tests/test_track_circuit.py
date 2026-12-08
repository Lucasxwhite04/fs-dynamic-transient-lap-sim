import numpy as np
import pytest

from lapsim.track.circuit import Circuit

R = 20.0


def circle(n=200, radius=R, clockwise=False):
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    if clockwise:
        theta = -theta
    return radius * np.cos(theta), radius * np.sin(theta)


def test_circle_curvature_is_one_over_radius():
    c = Circuit.from_xy(*circle())
    assert np.allclose(c.curvature, 1 / R, rtol=1e-3)


def test_anticlockwise_is_positive_clockwise_is_negative():
    assert np.all(Circuit.from_xy(*circle()).curvature > 0)
    assert np.all(Circuit.from_xy(*circle(clockwise=True)).curvature < 0)


def test_straight_has_zero_curvature():
    c = Circuit.from_xy(np.linspace(0, 100, 51), np.zeros(51))
    assert np.allclose(c.curvature, 0.0)
    assert c.length == pytest.approx(100.0)


def test_distance_starts_at_zero_and_increases():
    c = Circuit.from_xy(*circle())
    assert c.s[0] == 0.0
    assert np.all(np.diff(c.s) > 0)


def test_repeated_closing_point_is_dropped():
    x, y = circle()
    x = np.append(x, [x[-1]])
    y = np.append(y, [y[-1]])
    c = Circuit.from_xy(x, y)
    assert np.all(np.isfinite(c.curvature))
    assert len(c.x) == len(x) - 1


def test_all_arrays_same_length():
    c = Circuit.from_xy(*circle())
    assert len(c.x) == len(c.s) == len(c.heading) == len(c.curvature)


def test_loads_csv(tmp_path):
    path = tmp_path / "track.csv"
    np.savetxt(path, np.column_stack(circle()), delimiter=",")
    c = Circuit.from_csv(path)
    assert np.allclose(c.curvature, 1 / R, rtol=1e-3)