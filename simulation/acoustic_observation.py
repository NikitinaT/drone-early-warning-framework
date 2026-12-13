"""Simple acoustic sensor-network observation model (proposal, preview stage).

Ground truth is a 3D trajectory in a local ENU frame (metres, z = height above
the anchor level). A sensor *hears* the UAV when the 3D slant distance is
within its range (with a detection probability), and may also report false
alarms. The only position information is the horizontal centroid of the
sensors that report a detection; no altitude and no trajectory reconstruction.
"""

import math

import numpy as np

_WGS84_A = 6378137.0
_WGS84_E2 = 6.69437999014e-3


def _radii(anchor_lat_deg):
    phi = math.radians(anchor_lat_deg)
    w = 1 - _WGS84_E2 * math.sin(phi) ** 2
    north_radius = _WGS84_A * (1 - _WGS84_E2) / w ** 1.5
    east_radius = _WGS84_A / math.sqrt(w) * math.cos(phi)
    return east_radius, north_radius


def lonlat_to_local(lon_deg, lat_deg, anchor_lon_deg, anchor_lat_deg):
    """Local tangent-plane east/north metres (accurate to centimetres within ~1 km)."""
    east_radius, north_radius = _radii(anchor_lat_deg)
    x = math.radians(lon_deg - anchor_lon_deg) * east_radius
    y = math.radians(lat_deg - anchor_lat_deg) * north_radius
    return x, y


def local_to_lonlat(x_m, y_m, anchor_lon_deg, anchor_lat_deg):
    """Inverse of lonlat_to_local."""
    east_radius, north_radius = _radii(anchor_lat_deg)
    return (anchor_lon_deg + math.degrees(x_m / east_radius),
            anchor_lat_deg + math.degrees(y_m / north_radius))


def piecewise_path(waypoints, times):
    """Constant-speed motion along waypoints over the full time span."""
    points = np.asarray(waypoints, dtype=float)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    s = (times - times[0]) / (times[-1] - times[0]) * cumulative[-1]
    return np.column_stack([np.interp(s, cumulative, points[:, k]) for k in range(3)])


def build_path(spec, times, rng):
    kind = spec["type"]
    if kind in ("transit", "climbing_turn"):
        return piecewise_path(spec["waypoints_m"], times)
    if kind == "approach_and_hover":
        start, target = (np.asarray(p, dtype=float) for p in spec["waypoints_m"])
        fraction = np.clip(times / spec["approach_s"], 0, 1)[:, None]
        path = start + fraction * (target - start)
        hovering = times > spec["approach_s"]
        path[hovering, :2] += rng.normal(0, spec["hover_wobble_m"], size=(hovering.sum(), 2))
        return path
    if kind == "loiter":
        angle = 2 * np.pi * (times - times[0]) / (times[-1] - times[0])
        cx, cy = spec["center_m"]
        r = spec["radius_m"]
        return np.column_stack([cx + r * np.cos(angle), cy + r * np.sin(angle),
                                np.full_like(times, spec["altitude_m"], dtype=float)])
    raise ValueError(f"Unknown path type {kind}")


def simulate_acoustic(truth_xyz, sensors_xyz, ranges_m, model, rng):
    """Return (heard[T, S] bool, in_range[T, S] bool, estimate_xy[T, 2] with NaN gaps)."""
    distances = np.linalg.norm(truth_xyz[:, None, :] - sensors_xyz[None, :, :], axis=2)
    in_range = distances <= np.asarray(ranges_m)[None, :]
    detected = in_range & (rng.random(in_range.shape) < model["detection_probability_in_range"])
    false_alarm = ~in_range & (rng.random(in_range.shape) < model["false_alarm_probability_per_sensor_per_s"])
    heard = detected | false_alarm
    estimate = np.full((len(truth_xyz), 2), np.nan)
    for t in range(len(truth_xyz)):
        if heard[t].any():
            estimate[t] = sensors_xyz[heard[t], :2].mean(axis=0)
    return heard, in_range, estimate
