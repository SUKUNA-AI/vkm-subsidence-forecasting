"""Rectangular column geometry and a synthetic local observation line."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def _interpolation_weights(centres: NDArray, positions: NDArray) -> NDArray:
    basis = np.eye(len(centres))
    return np.array([np.interp(positions, centres, row) for row in basis]).T


@dataclass(frozen=True)
class Geometry:
    """Deep seam followed by shallow seam. Columns use row-major (y, x) order.

    Depths are positive downward, geometry z is positive upward, and all
    distances are in metres. Extraction fractions apply to full cell area.
    `extraction_support` bounds the cumulative removed fraction on each seam.
    """

    nx: int
    ny: int
    dx_m: float
    dy_m: float
    floor_depth_m: NDArray
    thickness_m: NDArray
    extraction_support: NDArray
    shallow_event_fractions: NDArray
    station_xyz_m: NDArray

    def __post_init__(self) -> None:
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 2 for v in (self.nx, self.ny)):
            raise ValueError("nx and ny must be integers of at least two")
        if not np.all(np.isfinite([self.dx_m, self.dy_m])) or min(self.dx_m, self.dy_m) <= 0:
            raise ValueError("cell dimensions must be finite and positive")
        shape = (2, self.nx * self.ny)
        for name in ("floor_depth_m", "thickness_m", "extraction_support", "shallow_event_fractions", "station_xyz_m"):
            arr = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if not np.isfinite(arr).all():
                raise ValueError(f"{name} must be finite")
            if name == "station_xyz_m":
                if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
                    raise ValueError("stations must have shape (stations, 3)")
            elif arr.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)

        deep_floor, shallow_floor = self.floor_depth_m
        deep_h, shallow_h = self.thickness_m
        if not (np.all(self.thickness_m > 0) and np.all(shallow_floor - shallow_h > 0) and
                np.all(deep_floor - deep_h > shallow_floor)):
            raise ValueError("seams must be below the datum, in depth order and separated")
        support = self.extraction_support
        shallow = self.shallow_event_fractions
        if np.any((support < 0) | (support > 1)) or np.any(shallow < 0):
            raise ValueError("invalid extraction fractions")
        if np.any(shallow.sum(axis=0) > support[1] + 1e-14):
            raise ValueError("cumulative shallow-seam extraction exceeds supported area")
        stations = self.station_xyz_m
        max_x, max_y = self.xy_m[-1]
        if np.any(stations[:, :2] < 0) or np.any(stations[:, :2] > [max_x, max_y]):
            raise ValueError("station positions must be inside the column centre bounds")
        if np.any(stations[:, 2] != 0):
            raise ValueError("stations must be on the zero-elevation surface datum")

    @property
    def xy_m(self) -> NDArray:
        x, y = np.meshgrid(np.arange(self.nx) * self.dx_m, np.arange(self.ny) * self.dy_m)
        return np.column_stack((x.ravel(), y.ravel()))

    @property
    def survey_weights(self) -> NDArray:
        """Along-line interpolation from the central row to station abscissae."""
        return _interpolation_weights(np.arange(self.nx) * self.dx_m, self.station_xyz_m[:, 0])

    @property
    def observation_weights(self) -> NDArray:
        """Bilinear interpolation from column centres to surface stations."""
        across = _interpolation_weights(np.arange(self.ny) * self.dy_m, self.station_xyz_m[:, 1])
        return np.einsum("si,sj->sij", across, self.survey_weights).reshape(len(across), -1)


def synthetic_geometry(
    nx: int = 8, ny: int = 3, *, dx_m: float = 65.0, dy_m: float = 55.0
) -> Geometry:
    """Construct an invented, heterogeneous pair of seams and excavation masks."""
    x, y = np.meshgrid(np.linspace(0.0, 1.0, nx), np.linspace(-1.0, 1.0, ny))
    x, y = x.ravel(), y.ravel()
    shallow_floor = 245.0 + 14.0 * x + 3.0 * y + 2.0 * np.sin(np.pi * x)
    deep_floor = shallow_floor + 29.0 + 3.0 * x - y
    thickness = np.vstack((6.0 + x + 0.3 * y, 4.0 + 0.6 * x - 0.2 * y))
    footprint = np.exp(-1.3 * y**2 - 3.0 * (x - 0.56)**2)
    support = np.vstack((0.82 * footprint, 0.72 * footprint))
    shallow_events = support[1] * np.vstack((0.40 * (1.0 - 0.70 * x), 0.38 * (0.25 + 0.75 * x)))
    station_x = np.linspace(0.0, (nx - 1) * dx_m, nx + 1)
    station_xyz = np.column_stack((station_x, np.full_like(station_x, (ny // 2) * dy_m), np.zeros_like(station_x)))
    return Geometry(nx, ny, dx_m, dy_m, np.vstack((deep_floor, shallow_floor)), thickness,
                    support, shallow_events, station_xyz)
