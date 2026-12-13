"""
Coordinate frames and vertical datum handling.

Key rule: never let a geoid correction fail silently. pyproj's default transform returns the
input height unchanged when the geoid grid is missing; with only_best=True it returns inf.
GeoidConverter checks for that and stops with a clear message.
"""
import numpy as np
from pyproj import Transformer

WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)


class DatumError(RuntimeError):
    pass


class GeoidConverter:
    """Orthometric <-> ellipsoidal heights for a compound CRS (e.g. EPSG:32637+5773, EPSG:7415).

    mode='pyproj'   : exact, uses PROJ geoid grids (install proj-data or enable PROJ network)
    mode='constant' : TEST ONLY - a fixed geoid undulation N (metres). Recorded in outputs.
    """

    def __init__(self, compound_crs, horizontal_crs, mode="pyproj", constant_n=None):
        self.compound, self.horizontal, self.mode, self.constant_n = compound_crs, horizontal_crs, mode, constant_n
        self.to_ll = Transformer.from_crs(horizontal_crs, "EPSG:4326", always_xy=True)
        if mode == "pyproj":
            self.t = Transformer.from_crs(compound_crs, "EPSG:4979", always_xy=True, only_best=True)
        elif mode == "constant":
            if constant_n is None:
                raise ValueError("constant mode needs constant_n")
        else:
            raise ValueError(mode)

    def undulation(self, E, N):
        """Geoid height N (m) such that h_ellipsoidal = H_orthometric + N."""
        E, N = np.atleast_1d(E).astype(float), np.atleast_1d(N).astype(float)
        if self.mode == "constant":
            return np.full(E.shape, float(self.constant_n))
        _, _, h = self.t.transform(E, N, np.zeros_like(E))
        h = np.asarray(h, float)
        if not np.all(np.isfinite(h)):
            raise DatumError(
                f"Geoid grid for {self.compound} is not available (PROJ returned inf). "
                "Install proj-data (conda install -c conda-forge proj-data) or run "
                "'pyproj.network.set_network_enabled(True)'. Refusing to continue silently.")
        return h

    def describe(self):
        return {"compound_crs": self.compound, "mode": self.mode,
                "constant_n_m": self.constant_n if self.mode == "constant" else None,
                "warning": "TEST ONLY constant geoid offset" if self.mode == "constant" else None}


def utm_to_lonlat(E, N, horizontal_crs):
    return Transformer.from_crs(horizontal_crs, "EPSG:4326", always_xy=True).transform(E, N)


def lonlat_to_utm(lon, lat, horizontal_crs):
    return Transformer.from_crs("EPSG:4326", horizontal_crs, always_xy=True).transform(lon, lat)


def geodetic_to_ecef(lon, lat, h):
    lon, lat = np.radians(lon), np.radians(lat)
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    return np.stack([(n + h) * np.cos(lat) * np.cos(lon),
                     (n + h) * np.cos(lat) * np.sin(lon),
                     (n * (1 - WGS84_E2) + h) * np.sin(lat)], axis=-1)


def ecef_to_geodetic(P):
    t = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)
    lon, lat, h = t.transform(P[:, 0], P[:, 1], P[:, 2])
    return np.asarray(lon), np.asarray(lat), np.asarray(h)


def enu_frame(lon0, lat0, h0):
    """4x4 matrix (float64) taking local East-North-Up metres to ECEF, origin at (lon0, lat0, h0)."""
    o = geodetic_to_ecef(np.array([lon0]), np.array([lat0]), np.array([h0]))[0]
    lo, la = np.radians(lon0), np.radians(lat0)
    e = np.array([-np.sin(lo), np.cos(lo), 0.0])
    n = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    u = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = e, n, u, o
    return M
