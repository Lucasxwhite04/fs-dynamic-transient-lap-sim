"""Track centreline geometry: distance, heading and curvature.

Ported from Circuit in the QSS functions.py.

Input CSV: two columns, x and y [m], no header, points in driving order.
Curvature sign follows ISO axes (y left): positive = left-hand turn.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Circuit:
    x: np.ndarray          # [m]
    y: np.ndarray          # [m]
    s: np.ndarray          # distance along the centreline [m]
    heading: np.ndarray    # direction of travel at each point [rad], unwrapped
    curvature: np.ndarray  # 1/R [1/m], positive = turning left

    @property
    def length(self) -> float:
        """Total centreline length [m]."""
        return float(self.s[-1])

    @classmethod
    def from_xy(cls, x, y) -> "Circuit":
        """Build a circuit from centreline coordinates."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        # Drop repeated points (e.g. a closed loop whose last point equals the
        # first). They give zero-length segments and infinite curvature.
        keep = np.concatenate(([True], (np.diff(x) != 0) | (np.diff(y) != 0)))
        x, y = x[keep], y[keep]
        if len(x) < 3:
            raise ValueError("need at least 3 distinct points")

        dx = np.diff(x)
        dy = np.diff(y)
        ds = np.hypot(dx, dy)
        s = np.concatenate(([0.0], np.cumsum(ds)))

        # Heading of each segment (between point i and i+1)
        seg_heading = np.unwrap(np.arctan2(dy, dx))

        # Curvature at interior points: change in heading / average segment length
        curvature = np.zeros(len(s))
        curvature[1:-1] = 2 * np.diff(seg_heading) / (ds[:-1] + ds[1:])
        curvature[0] = curvature[1]
        curvature[-1] = curvature[-2]

        # Heading at each point: use the segment leaving it (last point reuses the last segment)
        heading = np.concatenate((seg_heading, seg_heading[-1:]))

        return cls(x=x, y=y, s=s, heading=heading, curvature=curvature)

    @classmethod
    def from_csv(cls, path: str | Path) -> "Circuit":
        """Load a circuit from a headerless x, y CSV."""
        data = np.loadtxt(path, delimiter=",", ndmin=2)
        return cls.from_xy(data[:, 0], data[:, 1])