import pytest

from lapsim.aero.constant import downforce, drag


def test_downforce_known_values():
    # 0.5 * 1.225 * 20^2 * 1.0 * 3.0 = 735 N
    assert downforce(20.0, 1.225, 1.0, 3.0) == pytest.approx(735.0)

def test_downforce_zero_speed():
    assert downforce(0.0, 1.225, 1.0, 3.0) == 0.0

def test_downforce_scales_with_speed_squared():
    f1 = downforce(10.0, 1.225, 1.0, 3.0)
    f2 = downforce(20.0, 1.225, 1.0, 3.0)
    assert f2 == pytest.approx(4.0*f1)

def test_drag_known_values():
    # 0.5 * 1.225 * 20^2 * 1.0 * 1.2 = 294 N
    assert drag(20.0, 1.225, 1.0, 1.2) == pytest.approx(294.0)