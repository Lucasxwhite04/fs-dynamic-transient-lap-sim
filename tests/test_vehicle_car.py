import dataclasses
from pathlib import Path

import pytest

from lapsim.constants import G
from lapsim.vehicle.car import Car

CAR_FILE = Path(__file__).parent.parent / "config/cars/ifr02.json"


@pytest.fixture
def car():
    return Car.from_json(CAR_FILE)


def test_loads_basic_values(car):
    assert car.name == "IFR02"
    assert car.mass_kg == 250
    assert car.wheelbase_m == 1.535


def test_tyre_parameters_are_loaded(car):
    assert car.tyre.FNOMIN == 1540


def test_kinematic_points_are_kept(car):
    assert car.kinematics["FL"]["contactPatch"] == [0, 0.6253, 0]


def test_cg_distances_add_up_to_wheelbase(car):
    assert car.cg_to_front_axle_m + car.cg_to_rear_axle_m == pytest.approx(car.wheelbase_m)


def test_front_weight_fraction(car):
    # b / L = (1.535 - 0.75) / 1.535
    assert car.front_weight_fraction == pytest.approx(0.785 / 1.535)


def test_total_mass_includes_driver(car):
    assert car.total_mass_kg == car.mass_kg + car.driver_mass_kg


def test_static_axle_loads_sum_to_total_weight(car):
    front, rear = car.static_axle_loads_n
    assert front + rear == pytest.approx(car.total_mass_kg * G)


def test_cg_outside_wheelbase_is_rejected(car):
    with pytest.raises(ValueError):
        dataclasses.replace(car, cg_to_front_axle_m=2.0)


def test_car_is_read_only(car):
    with pytest.raises(dataclasses.FrozenInstanceError):
        car.mass_kg = 300


# --- drivetrain ---------------------------------------------------------------

def test_powertrain_ratios_include_final_drive(car):
    assert car.powertrain.ratios[0] == pytest.approx(6.5 * 32 / 12, rel=1e-6)
    assert len(car.powertrain.ratios) == 6


def test_powertrain_efficiency_comes_from_car(car):
    assert car.powertrain.efficiency == 0.8


@pytest.mark.parametrize(
    "speed, force, gear",
    [(0.0, 2313.386, 1), (10.0, 2386.951, 1), (20.0, 1317.26, 3), (30.0, 923.468, 5)],
)
def test_ninja400_matches_original_qss(car, speed, force, gear):
    # Reference: QSS tractiveForce with the Ninja400 data from load_car
    state = car.powertrain.drive(speed, car.tyre_radius_r_m)
    assert state.force == pytest.approx(force, abs=1e-3)
    assert state.gear == gear


def test_unknown_diff_type_rejected(car):
    with pytest.raises(ValueError):
        dataclasses.replace(car, diff_type="torsen")