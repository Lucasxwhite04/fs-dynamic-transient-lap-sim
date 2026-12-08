import math
from pathlib import Path

import numpy as np
import pytest

from lapsim.tyre.pacejka import (
    PacejkaParams,
    combined_forces,
    lateral_force,
    longitudinal_force,
)

PARAMS_FILE = Path(__file__).parent.parent / "config/components/tyres/pacejka_params.json"
P = PacejkaParams.from_json(PARAMS_FILE)
FZ = 770.0  # roughly static corner load of an FS car [N]
DEG = math.radians(1.0)


# --- regression: must match the original QSS tyres.py ----------------------
# Reference values were produced by magicFormulaFy / magicFormulaFx in the
# QSS repo. limit_e=False reproduces the original exactly.

@pytest.mark.parametrize(
    "alpha_deg, fz, camber, expected",
    [
        (5, 770, 0, -1249.7551842130283),
        (-8, 400, -2, 765.0480758571458),
        (3, 1100, -1, -1361.3242599928585),
    ],
)
def test_lateral_matches_original(alpha_deg, fz, camber, expected):
    fy = lateral_force(P, alpha_deg * DEG, fz, camber, limit_e=False)
    assert fy == pytest.approx(expected)


@pytest.mark.parametrize(
    "kappa, fz, camber, expected",
    [
        (0.1, 770, 0, 1310.2533214759992),
        (-0.15, 400, -2, -828.0569270622794),
        (0.05, 1100, -1, 1190.248897940736),
    ],
)
def test_longitudinal_matches_original(kappa, fz, camber, expected):
    fx = longitudinal_force(P, kappa, fz, camber, limit_e=False)
    assert fx == pytest.approx(expected)


# --- sign conventions ---------------------------------------------------------

def test_positive_slip_angle_gives_negative_fy():
    # Convention of this fit (PKY1 < 0). The vehicle model relies on this.
    assert lateral_force(P, 5 * DEG, FZ) < 0


def test_positive_slip_ratio_gives_positive_fx():
    assert longitudinal_force(P, 0.1, FZ) > 0


# --- physical behaviour -------------------------------------------------------

def test_more_load_gives_more_force_but_lower_mu():
    alphas = np.radians(np.linspace(1, 15, 50))
    peak_light = np.max(np.abs(lateral_force(P, alphas, 400.0)))
    peak_heavy = np.max(np.abs(lateral_force(P, alphas, 800.0)))
    assert peak_heavy > peak_light                 # more load, more force
    assert peak_heavy / 800.0 < peak_light / 400.0  # but lower mu (load sensitivity)


def test_no_load_gives_no_force():
    assert lateral_force(P, 5 * DEG, 0.0) == 0.0
    fx, fy = combined_forces(P, 0.1, 5 * DEG, -100.0)
    assert fx == 0.0 and fy == 0.0


def test_works_on_arrays():
    alphas = np.radians([1.0, 2.0, 3.0])
    assert lateral_force(P, alphas, FZ).shape == (3,)


# --- combined slip ------------------------------------------------------------

def test_combined_equals_pure_lateral_when_no_slip_ratio():
    _, fy = combined_forces(P, 0.0, 5 * DEG, FZ)
    assert fy == pytest.approx(lateral_force(P, 5 * DEG, FZ))


def test_combined_equals_pure_longitudinal_when_no_slip_angle():
    fx, _ = combined_forces(P, 0.08, 0.0, FZ)
    assert fx == pytest.approx(longitudinal_force(P, 0.08, FZ))


def test_braking_reduces_lateral_force():
    _, fy_pure = combined_forces(P, 0.0, 5 * DEG, FZ)
    _, fy_braking = combined_forces(P, -0.1, 5 * DEG, FZ)
    assert abs(fy_braking) < abs(fy_pure)


def test_cornering_reduces_longitudinal_force():
    fx_pure, _ = combined_forces(P, 0.08, 0.0, FZ)
    fx_cornering, _ = combined_forces(P, 0.08, 5 * DEG, FZ)
    assert abs(fx_cornering) < abs(fx_pure)