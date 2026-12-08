"""Vehicle parameters, loaded from config/cars/*.json.

All values are SI unless the field name says otherwise (e.g. _deg).
Axes follow ISO 8855: x forward, y left, z up. Hardpoint coordinates in
`kinematics` use the same axes with the origin on the ground below the
front axle centreline.

Tyre radius: tyre_radius_f_m / tyre_radius_r_m are the ONLY radii used
anywhere in the sim (drive force, wheel speed, slip ratio). The tyre file's
UNLOADED_RADIUS is not used.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from lapsim.constants import G
from lapsim.powertrain.differential import DIFF_TYPES
from lapsim.powertrain.gearbox import Powertrain
from lapsim.tyre.pacejka import PacejkaParams


@dataclass(frozen=True)
class Car:
    name: str

    # Mass and inertia
    mass_kg: float              # car only, WITHOUT driver
    driver_mass_kg: float
    cg_to_front_axle_m: float   # distance a, rearwards from front axle (car + driver)
    cg_height_m: float          # h, above ground (car + driver)
    yaw_inertia_kgm2: float     # Izz about the CG (car + driver)

    # Geometry
    wheelbase_m: float
    track_f_m: float
    track_r_m: float

    # Aero (cl positive = downforce)
    cl: float
    cd: float
    frontal_area_m2: float
    cop_to_front_axle_m: float  # centre of pressure, rearwards from front axle

    # Tyres
    tyre_radius_f_m: float
    tyre_radius_r_m: float
    tyre_width_f_m: float
    tyre_width_r_m: float
    tyre: PacejkaParams

    # Alignment
    static_camber_f_deg: float
    static_camber_r_deg: float
    static_toe_f_deg: float
    static_toe_r_deg: float

    # Suspension (component rates, not wheel rates)
    k_spring_f_n_per_m: float
    k_spring_r_n_per_m: float
    k_arb_f_nm_per_rad: float
    k_arb_r_nm_per_rad: float
    motion_ratio_f: float
    motion_ratio_r: float

    # Drivetrain and brakes
    powertrain: Powertrain
    final_drive: float                # engine gear ratios are multiplied by this
    driveline_efficiency: float       # [-]
    inertia_engine_kgm2: float
    inertia_drivetrain_kgm2: float
    inertia_wheel_kgm2: float         # per wheel
    c_rolling_resistance: float       # [-], force = c * m * g
    shift_time_s: float
    diff_type: str                    # "open", "lsd" or "locked"
    torque_bias_ratio: float          # for "lsd"
    brake_bias: float                 # front fraction of total brake force [-]

    # Suspension hardpoints, kept raw for the later kinematics model
    kinematics: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.diff_type not in DIFF_TYPES:
            raise ValueError(f"diff_type must be one of {DIFF_TYPES}")
        if not 0 < self.brake_bias < 1:
            raise ValueError("brake_bias must be between 0 and 1")
        if self.mass_kg <= 0:
            raise ValueError("mass_kg must be positive")
        if self.driver_mass_kg < 0:
            raise ValueError("driver_mass_kg must not be negative")
        if not 0 < self.cg_to_front_axle_m < self.wheelbase_m:
            raise ValueError("CG must lie between the axles")
        if not 0 <= self.cop_to_front_axle_m <= self.wheelbase_m:
            raise ValueError("centre of pressure must lie between the axles")
        if self.yaw_inertia_kgm2 <= 0:
            raise ValueError("yaw_inertia_kgm2 must be positive")

    # --- derived quantities ---------------------------------------------------

    @property
    def total_mass_kg(self) -> float:
        """Car plus driver [kg]. Use this in all equations of motion."""
        return self.mass_kg + self.driver_mass_kg

    @property
    def cg_to_rear_axle_m(self) -> float:
        """Distance b from CG to rear axle [m]."""
        return self.wheelbase_m - self.cg_to_front_axle_m

    @property
    def front_weight_fraction(self) -> float:
        """Static fraction of weight on the front axle, b / L [-]."""
        return self.cg_to_rear_axle_m / self.wheelbase_m

    @property
    def aero_front_fraction(self) -> float:
        """Fraction of downforce on the front axle (aero balance) [-]."""
        return (self.wheelbase_m - self.cop_to_front_axle_m) / self.wheelbase_m

    @property
    def static_axle_loads_n(self) -> tuple[float, float]:
        """Static (front, rear) axle loads [N], no aero."""
        weight = self.total_mass_kg * G
        return weight * self.front_weight_fraction, weight * (1 - self.front_weight_fraction)

    # --- loading --------------------------------------------------------------

    @classmethod
    def from_json(cls, path: str | Path) -> "Car":
        """Load a car from JSON. `tyre_file` is resolved relative to the car file."""
        path = Path(path)
        with open(path, "r") as file:
            data = json.load(file)

        tyre_path = path.parent / data.pop("tyre_file")
        data["tyre"] = PacejkaParams.from_json(tyre_path)

        engine_path = path.parent / data.pop("engine_file")
        data["powertrain"] = Powertrain.from_engine_json(
        engine_path,
        data["final_drive"],
        data["driveline_efficiency"],
        engine_inertia=data["inertia_engine_kgm2"],
        )
        return cls(**data)