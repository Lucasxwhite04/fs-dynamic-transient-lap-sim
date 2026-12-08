"""Pacejka Magic Formula 6.1 tyre model (forces only).

Team's QSS tyres.py, with combined slip added.

Units and sign conventions (same as the fitted .json, TYDEX/TIR style):
    slip_angle   [rad]  positive slip angle gives NEGATIVE Fy with these
                        parameters (PKY1 < 0). The vehicle model must use
                        the same slip-angle definition the fit used.
    slip_ratio   [-]    positive = wheel faster than road = driving, Fx > 0
    fz           [N]    vertical load, positive into the ground
    camber_deg   [deg]  inclination angle
    pressure     [Pa]   inflation pressure; None = nominal (NOMPRES)

Not included: aligning moment Mz (QBZ/QCZ/... parameters), turn slip.
"""

import json
from pathlib import Path

import numpy as np


class PacejkaParams:
    """Magic Formula coefficients, accessed as attributes (e.g. p.PCY1)."""

    def __init__(self, coefficients: dict):
        for key, value in coefficients.items():
            setattr(self, key, value)

    @classmethod
    def from_json(cls, path: str | Path) -> "PacejkaParams":
        """Load coefficients from a JSON file."""
        with open(path, "r") as file:
            return cls(json.load(file))


# shared helpers 

def _safe_sign(x):
    """np.sign but returning +1 where x == 0 (avoids divide-by-zero tricks)."""
    s = np.sign(x)
    return np.where(s == 0, 1.0, s)


def _no_zero(x):
    """Nudge x away from zero by one floating-point step, keeping its sign."""
    return x + np.spacing(np.abs(x)) * _safe_sign(x)


def _magic(b, c, e, x):
    """Core Magic Formula shape: sin(C atan(Bx - E(Bx - atan(Bx))))."""
    bx = b * x
    return np.sin(c * np.arctan(bx - e * (bx - np.arctan(bx))))


def _weight(b, c, e, x):
    """Combined-slip weighting shape: cos(C atan(Bx - E(Bx - atan(Bx))))."""
    bx = b * x
    return np.cos(c * np.arctan(bx - e * (bx - np.arctan(bx))))


def _load_and_pressure(p, fz, pressure):
    """Return (Fz0', dfz, dpi): nominal load, normalised load and pressure changes."""
    fz0 = p.FNOMIN * p.LFZO
    dfz = (fz - fz0) / fz0
    if pressure is None:
        pressure = p.NOMPRES
    dpi = (pressure - p.NOMPRES) / p.NOMPRES
    return fz0, dfz, dpi


def _camber(camber_deg):
    """Return gamma* = sin(camber) from degrees."""
    return np.sin(np.radians(camber_deg))


# pure slip 

def _pure_lateral(p, slip_angle, fz, camber_deg, pressure, limit_e):
    """Return (Fy0, mu_y). mu_y is needed by the combined-slip equations."""
    fz0, dfz, dpi = _load_and_pressure(p, fz, pressure)
    g = _camber(camber_deg)

    cy = p.LCY * p.PCY1

    mu_y = (
        (p.PDY1 + p.PDY2 * dfz)
        * (1 + p.PPY3 * dpi + p.PPY4 * dpi**2)
        * (1 - p.PDY3 * g**2)
        * p.LMUY
    )
    dy = mu_y * fz

    # Cornering stiffness: slope of Fy vs slip angle at zero slip [N/rad]
    kya = (
        p.PKY1 * fz0
        * (1 + p.PPY1 * dpi)
        * (1 - p.PKY3 * np.abs(g))
        * np.sin(p.PKY4 * np.arctan(fz / fz0 / ((p.PKY2 + p.PKY5 * g**2) * (1 + p.PPY2 * dpi))))
        * p.LKY
    )

    svy_g = p.LKYC * p.LMUY * fz * (p.PVY3 + p.PVY4 * dfz) * g
    kyg0 = fz * (p.PKY6 + p.PKY7 * dfz) * (1 + p.PPY5 * dpi) * p.LKYC
    svy = p.LMUY * p.LVY * fz * (p.PVY1 + p.PVY2 * dfz) + svy_g
    shy = p.LHY * (p.PHY1 + p.PHY2 * dfz) + (kyg0 * g - svy_g) / _no_zero(kya)

    alpha_y = slip_angle + shy

    ey = (
        (p.PEY1 + p.PEY2 * dfz)
        * (1 + p.PEY5 * g**2 - (p.PEY3 + p.PEY4 * g) * _safe_sign(alpha_y))
        * p.LEY
    )
    if limit_e:
        ey = np.minimum(ey, 1.0)  # MF 6.1 requires Ey <= 1

    by = kya / _no_zero(cy * dy)

    fy0 = dy * _magic(by, cy, ey, alpha_y) + svy
    return fy0, mu_y


def _pure_longitudinal(p, slip_ratio, fz, camber_deg, pressure, limit_e):
    """Return Fx0."""
    _, dfz, dpi = _load_and_pressure(p, fz, pressure)
    g = _camber(camber_deg)

    cx = p.LCX * p.PCX1

    mu_x = (
        (p.PDX1 + p.PDX2 * dfz)
        * (1 + p.PPX3 * dpi + p.PPX4 * dpi**2)
        * (1 - p.PDX3 * g**2)
        * p.LMUX
    )
    dx = mu_x * fz

    # Longitudinal slip stiffness: slope of Fx vs slip ratio at zero slip [N]
    kxk = (
        fz * (p.PKX1 + p.PKX2 * dfz)
        * np.exp(p.PKX3 * dfz)
        * (1 + p.PPX1 * dpi + p.PPX2 * dpi**2)
        * p.LKX
    )

    shx = (p.PHX1 + p.PHX2 * dfz) * p.LHX
    svx = fz * (p.PVX1 + p.PVX2 * dfz) * p.LVX * p.LMUX

    kappa_x = slip_ratio + shx

    ex = (p.PEX1 + p.PEX2 * dfz + p.PEX3 * dfz**2) * (1 - p.PEX4 * _safe_sign(kappa_x)) * p.LEX
    if limit_e:
        ex = np.minimum(ex, 1.0)

    bx = kxk / _no_zero(cx * dx)

    return dx * _magic(bx, cx, ex, kappa_x) + svx


def lateral_force(p, slip_angle, fz, camber_deg=0.0, pressure=None, limit_e=True):
    """Return pure-slip lateral force Fy [N] (no longitudinal slip)."""
    fy0, _ = _pure_lateral(p, slip_angle, fz, camber_deg, pressure, limit_e)
    return np.where(fz > 0, fy0, 0.0)


def longitudinal_force(p, slip_ratio, fz, camber_deg=0.0, pressure=None, limit_e=True):
    """Return pure-slip longitudinal force Fx [N] (no slip angle)."""
    fx0 = _pure_longitudinal(p, slip_ratio, fz, camber_deg, pressure, limit_e)
    return np.where(fz > 0, fx0, 0.0)


# --- combined slip ------------------------------------------------------------

def combined_forces(
    p, slip_ratio, slip_angle, fz, camber_deg=0.0, pressure=None, limit_e=True
):
    """Return (Fx, Fy) [N] with both slip ratio and slip angle present.

    The pure-slip forces are scaled by weighting functions Gx_alpha and Gy_kappa
    (both 1 when the other slip is zero), so a tyre that is braking or driving
    has less lateral grip and vice versa.
    """
    _, dfz, _ = _load_and_pressure(p, fz, pressure)
    g = _camber(camber_deg)

    fx0 = _pure_longitudinal(p, slip_ratio, fz, camber_deg, pressure, limit_e)
    fy0, mu_y = _pure_lateral(p, slip_angle, fz, camber_deg, pressure, limit_e)

    # Fx reduced by slip angle
    shx_a = p.RHX1
    alpha_s = slip_angle + shx_a
    bx_a = (p.RBX1 + p.RBX3 * g**2) * np.cos(np.arctan(p.RBX2 * slip_ratio)) * p.LXAL
    cx_a = p.RCX1
    ex_a = p.REX1 + p.REX2 * dfz
    if limit_e:
        ex_a = np.minimum(ex_a, 1.0)
    gx_a = _weight(bx_a, cx_a, ex_a, alpha_s) / _weight(bx_a, cx_a, ex_a, shx_a)
    fx = gx_a * fx0

    # Fy reduced by slip ratio
    shy_k = p.RHY1 + p.RHY2 * dfz
    kappa_s = slip_ratio + shy_k
    by_k = (p.RBY1 + p.RBY4 * g**2) * np.cos(np.arctan(p.RBY2 * (slip_angle - p.RBY3))) * p.LYKA
    cy_k = p.RCY1
    ey_k = p.REY1 + p.REY2 * dfz
    if limit_e:
        ey_k = np.minimum(ey_k, 1.0)
    gy_k = _weight(by_k, cy_k, ey_k, kappa_s) / _weight(by_k, cy_k, ey_k, shy_k)

    # Slip-ratio-induced lateral force ("ply steer" type term); zero for this fit
    dvy_k = mu_y * fz * (p.RVY1 + p.RVY2 * dfz + p.RVY3 * g) * np.cos(np.arctan(p.RVY4 * slip_angle))
    svy_k = dvy_k * np.sin(p.RVY5 * np.arctan(p.RVY6 * slip_ratio)) * p.LVYKA

    fy = gy_k * fy0 + svy_k

    on_ground = fz > 0
    return np.where(on_ground, fx, 0.0), np.where(on_ground, fy, 0.0)