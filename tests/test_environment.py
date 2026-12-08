from pathlib import Path

import pytest

from lapsim.environment import Environment

ENV_FILE = Path(__file__).parent.parent / "config/environment.json"


def test_standard_atmosphere_density():
    # ISA sea level: 15 degC, 101325 Pa -> 1.225 kg/m^3 (the value the QSS used)
    env = Environment(ambient_temp_c=15.0, ambient_pressure_pa=101325.0)
    assert env.air_density == pytest.approx(1.225, abs=1e-3)


def test_hotter_air_is_less_dense():
    cold = Environment(ambient_temp_c=10.0, ambient_pressure_pa=101325.0)
    hot = Environment(ambient_temp_c=35.0, ambient_pressure_pa=101325.0)
    assert hot.air_density < cold.air_density


def test_loads_default_file():
    env = Environment.from_json(ENV_FILE)
    assert env.air_density == pytest.approx(1.225, abs=1e-3)


def test_invalid_pressure_rejected():
    with pytest.raises(ValueError):
        Environment(ambient_temp_c=15.0, ambient_pressure_pa=0.0)