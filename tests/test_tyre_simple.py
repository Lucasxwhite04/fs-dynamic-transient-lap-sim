import pytest

from lapsim.tyre.simple import max_grip

def test_max_grip():
    assert max_grip(1000.0, 1.2) == pytest.approx(1200.0)

def test_max_grip_zero_load():
    assert max_grip(0.0, 1.2) == 0.0

def test_max_grip_double_load():
    f1 = max_grip(1000.0, 1.2)
    f2 = max_grip(2000.0, 1.2)
    assert f2 == pytest.approx(2.0*f1)