"""Engine + gearbox: drive torque at the wheels for a given road speed.

Ported from tractiveForce in the QSS functions.py. Gear selection is ideal:
at each speed the gear giving the most force is used (no shift time).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np


class DriveState(NamedTuple):
    force: float          # tractive force at the contact patch [N]
    gear: int             # selected gear (1 = first)
    engine_rpm: float     # [rpm], nan if no gear is usable
    engine_torque: float  # [Nm] at the crank


@dataclass(frozen=True)
class Powertrain:
    rpms: tuple[float, ...]       # torque-curve speeds [rpm], increasing
    torques: tuple[float, ...]    # engine torque at each rpm [Nm]
    ratios: tuple[float, ...]     # overall ratio per gear, engine rev per wheel rev
    efficiency: float             # driveline efficiency [-]
    rpm_min: float                # lowest usable engine speed [rpm]
    rpm_max: float                # rev limit [rpm]
    launch_rpm: float             # engine speed held while the clutch slips [rpm]
    clutch_torque_limit: float | None = None  # [Nm] at gearbox input, None = no limit
    engine_inertia: float = 0.0   # crank + clutch + gearbox input inertia [kg m^2]

    def __post_init__(self):
        if len(self.rpms) != len(self.torques):
            raise ValueError("rpms and torques must be the same length")
        if not self.ratios:
            raise ValueError("need at least one gear")
        if not 0 < self.efficiency <= 1:
            raise ValueError("efficiency must be in (0, 1]")

        if any(b <= a for a, b in zip(self.rpms, self.rpms[1:])):
            raise ValueError("rpms must be strictly increasing")
        if any(b >= a for a, b in zip(self.ratios, self.ratios[1:])):
            raise ValueError("ratios must decrease from first to top gear")
        if not self.rpm_min <= self.launch_rpm <= self.rpm_max:
            raise ValueError("launch_rpm must be between rpm_min and rpm_max")
        
    @classmethod
    def from_engine_json(
        cls,
        path: str | Path,
        final_drive: float,
        efficiency: float,
        engine_inertia: float = 0.0,
    ) -> "Powertrain":
        """Build a powertrain from an engine file plus the car's final drive.

        Engine gear_ratios include the primary reduction; overall ratio per
        gear = gear_ratio * final_drive.
        """
        with open(path, "r") as file:
            engine = json.load(file)
        return cls(
            rpms=tuple(engine["rpms"]),
            torques=tuple(engine["torques_nm"]),
            engine_inertia=engine_inertia,
            ratios=tuple(r * final_drive for r in engine["gear_ratios"]),
            efficiency=efficiency,
            rpm_min=engine["rpm_min"],
            rpm_max=engine["rpm_max"],
            launch_rpm=engine["launch_rpm"],
        )

    def engine_torque(self, rpm: float) -> float:
        """Engine torque from the torque curve [Nm] (linear interpolation)."""
        return float(np.interp(rpm, self.rpms, self.torques))

    def equivalent_mass(self, gear: int, wheel_radius: float) -> float:
        """Engine inertia seen as extra translating mass in this gear [kg].
        From kinetic energy: 0.5 * I_e * omega_e^2 = 0.5 * m_eq * v^2,
        with omega_e = G * v / R, so m_eq = I_e * G^2 / R^2.
        """
        ratio = self.ratios[gear - 1]
        return self.engine_inertia * ratio**2 / wheel_radius**2
    
    def drive(self, speed: float, wheel_radius: float, min_gear: int = 1) -> DriveState:
        """Return the maximum tractive force and the gear that gives it.

        Args:
            speed: Road speed [m/s]. Negative values are treated as 0.
            wheel_radius: Driven-wheel rolling radius [m].
            min_gear: Lowest gear allowed (e.g. to stop downshifts).
        """
        wheel_omega = max(speed, 0.0) / wheel_radius   # [rad/s]
        to_rpm = 60 / (2 * np.pi)
        min_gear = max(1, int(min_gear))

        # Launch: too slow for first gear, so the clutch slips until first gear reaches launch_rpm
        rpm_first = wheel_omega * self.ratios[0] * to_rpm
        if rpm_first < self.launch_rpm and min_gear <= 1:           #changed from min_rpm so no jump.
            torque = self.engine_torque(self.launch_rpm)
            if self.clutch_torque_limit is not None:
                torque = min(torque, self.clutch_torque_limit)
            force = torque * self.ratios[0] * self.efficiency / wheel_radius
            return DriveState(force, 1, self.launch_rpm, torque)

        # Otherwise: try every allowed gear, keep the one with most force
        best = DriveState(0.0, min_gear, float("nan"), 0.0)
        for gear, ratio in enumerate(self.ratios, start=1):
            if gear < min_gear:
                continue
            rpm = wheel_omega * ratio * to_rpm
            if self.rpm_min <= rpm <= self.rpm_max:
                torque = self.engine_torque(rpm)
                force = torque * ratio * self.efficiency / wheel_radius
                if force > best.force:
                    best = DriveState(force, gear, rpm, torque)

        # Faster than the rev limit allows in top gear: sit on the limiter
        if best.force == 0.0 and wheel_omega * self.ratios[-1] * to_rpm > self.rpm_max:
            return DriveState(0.0, len(self.ratios), self.rpm_max, 0.0)
        return best