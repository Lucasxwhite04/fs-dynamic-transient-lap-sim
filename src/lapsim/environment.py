"""Ambient conditions for a simulation run, loaded from config/environment.json."""

import json
from dataclasses import dataclass
from pathlib import Path

from lapsim.constants import R_AIR, ZERO_CELSIUS_K


@dataclass(frozen=True)
class Environment:
    ambient_temp_c: float       # air temperature [degC]
    ambient_pressure_pa: float  # absolute air pressure [Pa]

    def __post_init__(self):
        if self.ambient_temp_c <= -ZERO_CELSIUS_K:
            raise ValueError("temperature below absolute zero")
        if self.ambient_pressure_pa <= 0:
            raise ValueError("ambient_pressure_pa must be positive")

    @property
    def air_density(self) -> float:
        """Dry-air density from the ideal gas law, rho = p / (R T) [kg/m^3]."""
        return self.ambient_pressure_pa / (R_AIR * (self.ambient_temp_c + ZERO_CELSIUS_K))

    @classmethod
    def from_json(cls, path: str | Path) -> "Environment":
        with open(path, "r") as file:
            return cls(**json.load(file))