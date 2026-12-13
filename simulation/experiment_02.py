"""Experiment 02: slow-drone trajectories near one protected object, observed by
an ideal tracker (O0) and by simple acoustic sensor networks (O1-O3).

Frame: local east/north/up metres from the anchor in config/experiment_02.json.
Ground truth, labels, and observations are produced separately. Labels use the
researcher-accepted threat rule on the TRUE trajectory only.
"""

import json
from pathlib import Path

import numpy as np

from simulation.acoustic_observation import simulate_acoustic

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "experiment_02.json"
SPLITS = ("training", "validation", "testing")
BEHAVIOURS = (
    "direct_approach_hover", "recon_orbit", "deceptive_approach", "zigzag_approach",
    "transit_far", "transit_near_or_high", "approach_and_retreat", "loiter_elsewhere",
)


def load_config(path=CONFIG):
    """Load the frozen public configuration (geometry in local metres only)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ geometry
def object_footprint(config):
    """Protected-building footprint as a closed polygon in local metres."""
    return np.array(config["protected_object"]["footprint_local_m"], dtype=float)


def polygon_centroid(poly):
    x, y = poly[:-1, 0], poly[:-1, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = cross.sum() / 2
    return np.array([((x + x1) * cross).sum() / (6 * area), ((y + y1) * cross).sum() / (6 * area)])


def distance_to_polygon(points, poly):
    """Horizontal distance from points (N, 2) to a closed polygon; 0 inside."""
    points = np.asarray(points, dtype=float)
    a, b = poly[:-1], poly[1:]
    ab = b - a
    ap = points[:, None, :] - a[None]
    t = np.clip((ap * ab[None]).sum(2) / (ab ** 2).sum(1)[None], 0, 1)
    nearest = a[None] + t[..., None] * ab[None]
    dist = np.linalg.norm(points[:, None, :] - nearest, axis=2).min(1)
    # even-odd rule for inside test
    x, y = points[:, 0:1], points[:, 1:2]
    crosses = ((a[None, :, 1] > y) != (b[None, :, 1] > y)) & (
        x < (b[None, :, 0] - a[None, :, 0]) * (y - a[None, :, 1]) / (b[None, :, 1] - a[None, :, 1] + 1e-12) + a[None, :, 0])
    inside = crosses.sum(1) % 2 == 1
    dist[inside] = 0.0
    return dist


def sensor_grid(condition):
    sensors, k = [], 0
    for y in condition["y_positions_m"]:
        for x in condition["x_positions_m"]:
            k += 1
            sensors.append({"id": f"N{k:02d}", "x_m": float(x), "y_m": float(y),
                            "present": f"N{k:02d}" not in condition["missing_sensors"]})
    return sensors


# ------------------------------------------------------------------ trajectories
def _start_point(config, rng):
    """Uniform point on a rectangle 50-300 m outside the perimeter."""
    px, py = config["research_area"]["perimeter_m"]["x"], config["research_area"]["perimeter_m"]["y"]
    d = rng.uniform(*config["research_area"]["start_buffer_m"])
    x0, x1, y0, y1 = px[0] - d, px[1] + d, py[0] - d, py[1] + d
    w, h = x1 - x0, y1 - y0
    s = rng.uniform(0, 2 * (w + h))
    if s < w:
        return np.array([x0 + s, y0])
    if s < w + h:
        return np.array([x1, y0 + s - w])
    if s < 2 * w + h:
        return np.array([x1 - (s - w - h), y1])
    return np.array([x0, y1 - (s - 2 * w - h)])


def _exit_point(config, rng):
    return _start_point(config, rng)


def _ring(center, radius, rng, toward=None, spread_deg=60.0):
    """Point at `radius` from center; optionally on the side facing `toward`."""
    if toward is None:
        angle = rng.uniform(0, 2 * np.pi)
    else:
        base = np.arctan2(toward[1] - center[1], toward[0] - center[0])
        angle = base + np.radians(rng.uniform(-spread_deg, spread_deg))
    return center + radius * np.array([np.cos(angle), np.sin(angle)])


def _orbit_legs(center, radius, z, speed, loops, rng):
    start = rng.uniform(0, 2 * np.pi)
    direction = rng.choice([-1, 1])
    angles = start + direction * np.linspace(0, 2 * np.pi * loops, int(16 * loops) + 1)
    return [("go", center + radius * np.array([np.cos(a), np.sin(a)]), z, speed) for a in angles]


def build_legs(behaviour, config, center, rng):
    """Return (start_xyz, legs). Leg: ("go", xy, z, speed) or ("hover", seconds)."""
    zlo, zhi = config["kinematics"]["altitude_m"]
    v = lambda lo=1.5, hi=6.0: rng.uniform(lo, min(hi, 6.0))
    start = np.r_[_start_point(config, rng), rng.uniform(40, min(140, zhi))]
    legs = []
    if behaviour == "direct_approach_hover":
        legs += [("go", _ring(center, rng.uniform(0, 40), rng), rng.uniform(20, 60), v(2, 6)),
                 ("hover", rng.uniform(30, 100))]
    elif behaviour == "recon_orbit":
        z = rng.uniform(30, 80)
        speed = v(2, 5)
        r = rng.uniform(50, 120)
        legs += _orbit_legs(center + rng.normal(0, 10, 2), r, z, speed, rng.choice([1, 1.5, 2]), rng)
    elif behaviour == "deceptive_approach":
        legs += [("go", _ring(center, rng.uniform(180, 260), rng), rng.uniform(40, 100), v(3, 7)),
                 ("hover", rng.uniform(5, 30)),
                 ("go", _ring(center, rng.uniform(0, 30), rng), rng.uniform(20, 60), v(2, 6)),
                 ("hover", rng.uniform(20, 60))]
    elif behaviour == "zigzag_approach":
        target = _ring(center, rng.uniform(0, 50), rng)
        direction = target - start[:2]
        normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
        for k, f in enumerate((0.3, 0.55, 0.8)):
            offset = (1 if k % 2 == 0 else -1) * rng.uniform(40, 80)
            legs += [("go", start[:2] + f * direction + offset * normal, rng.uniform(30, 80), v(2, 6)),
                     ("hover", rng.uniform(3, 15))]
        legs += [("go", target, rng.uniform(25, 70), v(2, 5)), ("hover", rng.uniform(10, 40))]
    elif behaviour == "transit_far":
        for _ in range(200):
            end = _exit_point(config, rng)
            if _segment_distance(start[:2], end, center) > 230:
                break
        legs += [("go", end, rng.uniform(zlo, zhi), v(2, 8))]
    elif behaviour == "transit_near_or_high":
        high = rng.random() < 0.5
        miss = rng.uniform(0, 40) if high else rng.uniform(160, 240)
        z = rng.uniform(100, zhi) if high else rng.uniform(20, 80)
        # Straight pass whose closest approach to the object centre is `miss`.
        heading = (center - start[:2]) / np.linalg.norm(center - start[:2])
        side = np.array([-heading[1], heading[0]]) * rng.choice([-1, 1])
        via = center + miss * side
        speed = v(2, 6)
        legs += [("go", via, z, speed), ("go", via + 1500 * heading, z, speed)]
    elif behaviour == "approach_and_retreat":
        # Comes toward the object, stops outside the 150 m loiter zone, then leaves.
        legs += [("go", _ring(center, rng.uniform(165, 230), rng, toward=start[:2], spread_deg=40),
                  rng.uniform(30, 100), v(2, 5)),
                 ("hover", rng.uniform(5, 20))]
    elif behaviour == "loiter_elsewhere":
        px, py = config["research_area"]["perimeter_m"]["x"], config["research_area"]["perimeter_m"]["y"]
        for _ in range(200):
            spot = np.array([rng.uniform(*px), rng.uniform(*py)])
            if np.linalg.norm(spot - center) > 260 and _segment_distance(start[:2], spot, center) > 200:
                break
        z = rng.uniform(30, 120)
        legs += [("go", spot, z, v(2, 6))]
        if rng.random() < 0.5:
            legs += [("hover", rng.uniform(60, 150))]
        else:
            legs += _orbit_legs(spot, rng.uniform(30, 80), z, v(1.5, 4), rng.choice([1, 2]), rng)
    else:
        raise ValueError(behaviour)
    # Leave: head away from the object from the last position and keep going.
    last = next((leg[1] for leg in reversed(legs) if leg[0] == "go"), start[:2])
    away = last - center
    if np.linalg.norm(away) < 1e-6:
        away = rng.normal(size=2)
    angle = np.arctan2(away[1], away[0]) + np.radians(rng.uniform(-35, 35))
    legs += [("go", last + 1500 * np.array([np.cos(angle), np.sin(angle)]), rng.uniform(40, zhi), v(2, 7))]
    return start, legs


def _segment_distance(a, b, p):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
    return np.linalg.norm(a + t * ab - p)


def sample_legs(start, legs, times, jitter_m, rng):
    knots_t, knots_p = [0.0], [start.astype(float)]
    for leg in legs:
        last = knots_p[-1]
        if leg[0] == "hover":
            knots_t.append(knots_t[-1] + leg[1])
            knots_p.append(last.copy())
        else:
            _, xy, z, speed = leg
            target = np.r_[xy, z]
            knots_t.append(knots_t[-1] + max(np.linalg.norm(target - last) / speed, 1e-6))
            knots_p.append(target)
        if knots_t[-1] >= times[-1]:
            break
    knots_t, knots_p = np.array(knots_t), np.array(knots_p)
    path = np.column_stack([np.interp(times, knots_t, knots_p[:, k]) for k in range(3)])
    path += rng.normal(0, jitter_m, path.shape)
    path[:, 2] = np.clip(path[:, 2], 5.0, None)
    return path


# ------------------------------------------------------------------ labels
def threat_label(truth, footprint, rule):
    dist = distance_to_polygon(truth[:, :2], footprint)
    near = (dist <= rule["near_zone_m"]) & (truth[:, 2] <= rule["near_zone_max_altitude_m"])
    within = dist <= rule["loiter_zone_m"]
    run, loiter = 0, np.zeros(len(truth), bool)
    for t, w in enumerate(within):
        run = run + 1 if w else 0
        loiter[t] = run >= rule["loiter_min_consecutive_s"]
    trigger = near | loiter
    onset = int(np.argmax(trigger)) if trigger.any() else None
    return {"threat": bool(trigger.any()), "onset_s": onset, "min_distance_m": float(dist.min()),
            "near_zone_hit": bool(near.any()), "loiter_hit": bool(loiter.any())}, dist


# ------------------------------------------------------------------ observations
def acoustic_observations(truth, condition, model, rng):
    """Simulate on the full grid, then drop missing sensors (common random numbers
    between conditions that share a grid)."""
    sensors = sensor_grid(condition)
    xyz = np.array([[s["x_m"], s["y_m"], model["sensor_height_m"]] for s in sensors])
    heard, in_range, _ = simulate_acoustic(truth, xyz, [model["range_m"]] * len(sensors), model, rng)
    present = np.array([s["present"] for s in sensors])
    heard = heard & present[None]
    if model.get("confirmation") == "neighbour_or_persistence":
        # Causal confirmation: keep a report only if an overlapping neighbour (centres
        # <= 2 x range apart) reports at the same second, or the same sensor reported
        # in the previous second. Suppresses isolated false alarms.
        gap = np.linalg.norm(xyz[:, None, :2] - xyz[None, :, :2], axis=2)
        neighbours = (gap <= 2 * model["range_m"]) & (gap > 0)
        neighbour_hit = (heard.astype(int) @ neighbours.astype(int)) > 0
        previous = np.vstack([np.zeros((1, heard.shape[1]), bool), heard[:-1]])
        heard = heard & (neighbour_hit | previous)
    estimate = np.full((len(truth), 2), np.nan)
    for t in np.flatnonzero(heard.any(1)):
        estimate[t] = xyz[heard[t], :2].mean(0)
    return sensors, heard, estimate


def generate_scenario(config, split_index, index, behaviour=None):
    seed = np.random.SeedSequence([config["random_seed"], split_index, index])
    truth_seq, o1_seq, grid160_seq = seed.spawn(3)
    rng = np.random.default_rng(truth_seq)
    steps = int(config["time"]["duration_s"] / config["time"]["sampling_interval_s"]) + 1
    times = np.arange(steps) * config["time"]["sampling_interval_s"]
    footprint = object_footprint(config)
    center = polygon_centroid(footprint)
    behaviour = behaviour or BEHAVIOURS[rng.integers(len(BEHAVIOURS))]
    start, legs = build_legs(behaviour, config, center, rng)
    truth = sample_legs(start, legs, times, config["kinematics"]["position_jitter_m"], rng)
    label, dist = threat_label(truth, footprint, config["threat_rule"])
    model = config["acoustic_model"]
    conditions = config["observation_conditions"]
    obs = {"O0": truth.copy()}
    obs["O1"] = acoustic_observations(truth, conditions["O1"], model, np.random.default_rng(o1_seq))
    for name in ("O2", "O3"):  # same draws: O3 differs from O2 only by the failed sensor
        obs[name] = acoustic_observations(truth, conditions[name], model, np.random.default_rng(grid160_seq))
    return {"behaviour": behaviour, "times": times, "truth": truth, "distance_m": dist,
            "label": label, "observations": obs}
