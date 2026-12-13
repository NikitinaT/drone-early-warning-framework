"""Experiment 02: early threat prediction for one protected object under ideal
and acoustic observations (DEWS-style observation windows).

Run from the EWRF root:
    python -B -m experiments.run_experiment_02 [--output-root PATH] [--sizes 1000 200 300]

Steps: generate scenarios -> save truth/labels/observations (separately) ->
extract identical features for every observation condition -> train
M1 (RF on O0 ideal), M2 (RF on O2 acoustic) on training split only, tune their
decision thresholds on validation only -> evaluate M0/M1/M2 on the test split
under O0-O3 -> metrics, bootstrap CIs, lead times, figures, report.
"""

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from simulation.experiment_02 import (
    SPLITS, distance_to_polygon, generate_scenario, load_config, object_footprint, polygon_centroid,
)

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("O0", "O1", "O2", "O3")
CONDITION_NAMES = {"O0": "Ideal track", "O1": "Dense acoustic (80)", "O2": "Base acoustic (17)",
                   "O3": "Base + failed sensor"}
WINDOWS = list(range(10, 241, 10))          # evaluation times (s) for anytime prediction
REPORT_WINDOWS = [10, 30, 60, 120, 180, 240]
FEATURES = [
    "available_fraction", "seconds_since_last", "n_available",
    "d_min", "d_last", "d_mean", "d_slope_30s", "closing_total",
    "seconds_within_75", "seconds_within_150", "longest_run_150",
    "approach_cosine_20s", "step_speed_mean", "spread_30s",
]
M0_DISTANCE_M = 75.0


# ------------------------------------------------------------------ data
def generate(config, sizes):
    footprint = object_footprint(config)
    truth_rows, label_rows, obs = [], [], {c: [] for c in CONDITIONS}
    series = {}
    for split_index, split in enumerate(SPLITS):
        for index in range(sizes[split]):
            s = generate_scenario(config, split_index, index)
            sid = f"exp02_{split}_{index:04d}"
            t = s["times"]
            tr = s["truth"]
            truth_rows.append(pd.DataFrame({"scenario_id": sid, "split": split, "t_s": t,
                                            "x_m": tr[:, 0], "y_m": tr[:, 1], "z_m": tr[:, 2],
                                            "distance_to_object_m": s["distance_m"]}))
            label_rows.append({"scenario_id": sid, "split": split, "behaviour": s["behaviour"],
                               "threat": int(s["label"]["threat"]), "onset_s": s["label"]["onset_s"],
                               "min_distance_m": s["label"]["min_distance_m"],
                               "near_zone_hit": s["label"]["near_zone_hit"], "loiter_hit": s["label"]["loiter_hit"],
                               "mean_speed_m_s": float(np.linalg.norm(np.diff(tr, axis=0), axis=1).mean()),
                               "path_length_m": float(np.linalg.norm(np.diff(tr, axis=0), axis=1).sum()),
                               "mean_altitude_m": float(tr[:, 2].mean())})
            for c in CONDITIONS:
                if c == "O0":
                    xy, n_heard = tr[:, :2].copy(), np.ones(len(t), int)
                else:
                    _, heard, xy = s["observations"][c]
                    n_heard = heard.sum(1)
                available = np.isfinite(xy[:, 0])
                obs[c].append(pd.DataFrame({"scenario_id": sid, "split": split, "t_s": t,
                                            "x_m": xy[:, 0], "y_m": xy[:, 1],
                                            "observation_available": available, "n_sensors": n_heard}))
                d = np.full(len(t), np.nan)
                if available.any():
                    d[available] = distance_to_polygon(xy[available], footprint)
                series[(c, sid)] = (xy, d)
    return (pd.concat(truth_rows, ignore_index=True), pd.DataFrame(label_rows),
            {c: pd.concat(v, ignore_index=True) for c, v in obs.items()}, series)


def window_features(xy, d, w, center):
    """Features from observations at t = 0..w only (causal). Same for every condition."""
    xy, d = xy[: w + 1], d[: w + 1]
    ok = np.isfinite(d)
    n = int(ok.sum())
    f = dict.fromkeys(FEATURES, 0.0)
    f["available_fraction"] = n / (w + 1)
    f["n_available"] = n
    if n == 0:
        f.update(seconds_since_last=w + 1, d_min=1000.0, d_last=1000.0, d_mean=1000.0)
        return f
    t = np.flatnonzero(ok)
    dv = d[ok]
    f["seconds_since_last"] = w - t[-1]
    f["d_min"], f["d_last"], f["d_mean"] = dv.min(), dv[-1], dv.mean()
    f["closing_total"] = dv[0] - dv[-1]
    recent = t >= w - 30
    if recent.sum() >= 2:
        f["d_slope_30s"] = np.polyfit(t[recent], dv[recent], 1)[0]
        f["spread_30s"] = float(np.linalg.norm(xy[t[recent]].std(0)))
    f["seconds_within_75"] = int((dv <= 75).sum())
    f["seconds_within_150"] = int((dv <= 150).sum())
    run = best = 0
    for value in (np.nan_to_num(d, nan=1e9) <= 150):
        run = run + 1 if value else 0
        best = max(best, run)
    f["longest_run_150"] = best
    last20 = t[t >= w - 20]
    if len(last20) >= 2:
        move = xy[last20[-1]] - xy[last20[0]]
        to_obj = center - xy[last20[-1]]
        norm = np.linalg.norm(move) * np.linalg.norm(to_obj)
        f["approach_cosine_20s"] = float(move @ to_obj / norm) if norm > 0 else 0.0
    consecutive = np.flatnonzero(np.diff(t) == 1)
    if len(consecutive):
        f["step_speed_mean"] = float(np.linalg.norm(xy[t[consecutive + 1]] - xy[t[consecutive]], axis=1).mean())
    return f


def build_features(labels, series, center):
    rows = []
    for c in CONDITIONS:
        for r in labels.itertuples():
            xy, d = series[(c, r.scenario_id)]
            for w in WINDOWS:
                f = window_features(xy, d, w, center)
                f.update(condition=c, scenario_id=r.scenario_id, split=r.split, window_s=w, threat=r.threat)
                rows.append(f)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ models
def fit_rf(train, seed):
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                   n_jobs=-1, random_state=seed)
    model.fit(train[FEATURES], train["threat"])
    return model


def tune_threshold(model, validation):
    """Youden's J (TPR - FPR) on validation, pooled over windows. Unlike F1 it does
    not reward the degenerate 'everything is a threat' decision."""
    probabilities = model.predict_proba(validation[FEATURES])[:, 1]
    y = validation["threat"].to_numpy().astype(bool)
    grid = np.linspace(0.05, 0.95, 91)
    scores = [((probabilities >= g) & y).sum() / y.sum() - ((probabilities >= g) & ~y).sum() / (~y).sum()
              for g in grid]
    return float(grid[int(np.argmax(scores))])


def predict(method, frame, models, thresholds):
    if method == "M0":
        return (frame["d_min"] <= M0_DISTANCE_M).astype(int).to_numpy()
    probabilities = models[method].predict_proba(frame[FEATURES])[:, 1]
    return (probabilities >= thresholds[method]).astype(int)


def metrics(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"precision": precision_score(y, p, zero_division=0), "recall": recall_score(y, p, zero_division=0),
            "f1": f1_score(y, p, zero_division=0), "fpr": fp / (fp + tn) if fp + tn else 0.0,
            "fnr": fn / (fn + tp) if fn + tp else 0.0, "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def bootstrap_f1(y, p, seed, n=2000):
    """Percentile bootstrap over test scenarios (vectorized F1)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    yy, pp = y[idx].astype(bool), p[idx].astype(bool)
    tp = (yy & pp).sum(1)
    denom = yy.sum(1) + pp.sum(1)
    values = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def lead_times(frame, labels):
    """First alarm time on the 10 s grid vs the true threat onset (threatening test flights).
    `frame` already has an `alarm` column."""
    onset = labels.set_index("scenario_id")["onset_s"]
    frame = frame.sort_values(["scenario_id", "window_s"])
    out = []
    for sid, g in frame.groupby("scenario_id"):
        alarms = g.loc[g["alarm"] == 1, "window_s"]
        first = float(alarms.iloc[0]) if len(alarms) else np.nan
        threat = int(g["threat"].iloc[0])
        out.append({"scenario_id": sid, "threat": threat, "first_alarm_s": first,
                    "onset_s": float(onset[sid]) if threat else np.nan,
                    "lead_s": float(onset[sid]) - first if threat and len(alarms) else np.nan})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ main
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--sizes", type=int, nargs=3, default=None)
    args = parser.parse_args()
    started = time.time()
    config = load_config()
    sizes = dict(zip(SPLITS, args.sizes)) if args.sizes else config["dataset_sizes"]
    root = args.output_root.resolve()
    if not root.is_relative_to(ROOT):
        raise ValueError("Output root must be inside EWRF")
    dirs = {k: root / v / "experiment_02" for k, v in (("truth", "datasets/ground_truth"),
                                                       ("obs", "datasets/sensor_observations"),
                                                       ("proc", "datasets/processed"),
                                                       ("res", "results"), ("fig", "figures"))}
    if any(p.exists() for k, p in dirs.items() if k != "fig"):
        raise FileExistsError("Experiment 02 outputs already exist; use a new --output-root")
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)

    print("Generating scenarios ...", flush=True)
    truth, labels, obs, series = generate(config, sizes)
    truth.to_csv(dirs["truth"] / "truth.csv", index=False, lineterminator="\n")
    labels.to_csv(dirs["truth"] / "labels.csv", index=False, lineterminator="\n")
    for c, frame in obs.items():
        frame.to_csv(dirs["obs"] / f"observations_{c}.csv", index=False, lineterminator="\n")

    print("Extracting features ...", flush=True)
    center = polygon_centroid(object_footprint(config))
    feats = build_features(labels, series, center)
    feats.to_csv(dirs["proc"] / "features.csv", index=False, lineterminator="\n")

    print("Training ...", flush=True)
    seed = config["random_seed"]
    part = lambda c, s: feats[(feats.condition == c) & (feats.split == s)]
    models = {"M1": fit_rf(part("O0", "training"), seed), "M2": fit_rf(part("O2", "training"), seed)}
    thresholds = {"M1": tune_threshold(models["M1"], part("O0", "validation")),
                  "M2": tune_threshold(models["M2"], part("O2", "validation"))}

    print("Evaluating ...", flush=True)
    rows, cms, leads = [], {}, []
    for c in CONDITIONS:
        test = part(c, "testing").copy()
        for method in ("M0", "M1", "M2"):
            test["alarm"] = predict(method, test, models, thresholds)
            for w in WINDOWS:
                frame = test[test.window_s == w]
                y = frame["threat"].to_numpy()
                p = frame["alarm"].to_numpy()
                row = {"condition": c, "method": method, "window_s": w, **metrics(y, p)}
                if w in REPORT_WINDOWS:
                    row["f1_ci_low"], row["f1_ci_high"] = bootstrap_f1(y, p, seed + w)
                rows.append(row)
                if w in (60, 240):
                    cms[(c, method, w)] = confusion_matrix(y, p, labels=[0, 1])
            lt = lead_times(test, labels)
            lt["condition"], lt["method"] = c, method
            leads.append(lt)
    results = pd.DataFrame(rows)
    leads = pd.concat(leads, ignore_index=True)
    results.to_csv(dirs["res"] / "metrics_by_window.csv", index=False, lineterminator="\n")
    leads.to_csv(dirs["res"] / "lead_times.csv", index=False, lineterminator="\n")

    importance = pd.DataFrame({"feature": FEATURES, "M1_ideal": models["M1"].feature_importances_,
                               "M2_acoustic": models["M2"].feature_importances_}).sort_values("M2_acoustic", ascending=False)
    importance.to_csv(dirs["res"] / "feature_importance.csv", index=False, lineterminator="\n")

    # ---------------- figures
    colors = {"M0": "tab:gray", "M1": "tab:blue", "M2": "tab:red"}
    names = {"M0": f"M0 distance rule (<= {M0_DISTANCE_M:.0f} m)", "M1": "M1 RF trained on ideal",
             "M2": "M2 RF trained on acoustic (O2)"}
    fig, axes = plt.subplots(2, 4, figsize=(20, 8.5), sharex=True, sharey="row")
    for j, c in enumerate(CONDITIONS):
        for method in ("M0", "M1", "M2"):
            r = results[(results.condition == c) & (results.method == method)]
            axes[0, j].plot(r.window_s, r.f1, "-o", ms=3, color=colors[method], label=names[method])
            axes[1, j].plot(r.window_s, r.fnr, "-o", ms=3, color=colors[method])
            axes[1, j].plot(r.window_s, r.fpr, "--", color=colors[method], alpha=0.6)
        axes[0, j].set_title(f"{c}: {CONDITION_NAMES[c]}")
        axes[0, j].grid(alpha=0.3)
        axes[1, j].grid(alpha=0.3)
        axes[1, j].set_xlabel("Observation window (s since first sample)")
    axes[0, 0].set_ylabel("F1 (test, 300 scenarios)")
    axes[1, 0].set_ylabel("Error rate: FNR solid, FPR dashed")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    axes[0, 0].set_ylim(0, 1.02)
    axes[1, 0].set_ylim(0, 1.02)
    fig.suptitle("Experiment 02: early threat prediction vs observation window, by observation condition", fontsize=13)
    fig.tight_layout()
    fig.savefig(dirs["fig"] / "f1_fnr_fpr_vs_window.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 4, figsize=(15, 10.5))
    for i, method in enumerate(("M0", "M1", "M2")):
        for j, c in enumerate(CONDITIONS):
            cm = cms[(c, method, 60)]
            ax = axes[i, j]
            ax.imshow(cm, cmap="Blues", vmin=0)
            for (a, b), v in np.ndenumerate(cm):
                ax.text(b, a, int(v), ha="center", va="center", fontsize=13,
                        color="white" if v > cm.max() / 2 else "black")
            ax.set_xticks([0, 1], ["pred safe", "pred threat"])
            ax.set_yticks([0, 1], ["true safe", "true threat"])
            ax.set_title(f"{method} on {c}", fontsize=10)
    fig.suptitle("Confusion matrices at a 60 s observation window (test split)", fontsize=13)
    fig.tight_layout()
    fig.savefig(dirs["fig"] / "confusion_matrices_60s.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    positions, data, ticks = [], [], []
    for j, c in enumerate(CONDITIONS):
        for k, method in enumerate(("M0", "M1", "M2")):
            v = leads[(leads.condition == c) & (leads.method == method) & (leads.threat == 1)].lead_s.dropna()
            positions.append(j * 4 + k)
            data.append(v.to_numpy() if len(v) else np.array([np.nan]))
            ticks.append(f"{method}\n{c}")
    box = ax.boxplot(data, positions=positions, widths=0.7, patch_artist=True, showfliers=False)
    for patch, pos in zip(box["boxes"], positions):
        patch.set_facecolor(list(colors.values())[pos % 4] if pos % 4 < 3 else "white")
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(positions, ticks, fontsize=8)
    ax.set_ylabel("Lead time = true onset - first alarm (s)\n> 0: warning before the threat condition")
    ax.set_title("Warning lead time for threatening test flights (alarmed flights only)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(dirs["fig"] / "lead_time.png", dpi=150)
    plt.close(fig)

    # ---------------- report
    summary_rows = []
    for c in CONDITIONS:
        for method in ("M0", "M1", "M2"):
            all_lt = leads[(leads.condition == c) & (leads.method == method)]
            lt = all_lt[all_lt.threat == 1]
            safe = all_lt[all_lt.threat == 0]
            for w in (30, 60, 120, 240):
                r = results[(results.condition == c) & (results.method == method) & (results.window_s == w)].iloc[0]
                summary_rows.append({"condition": c, "method": method, "window_s": w,
                                     "precision": r.precision, "recall": r.recall, "f1": r.f1,
                                     "f1_95ci": f"[{r.f1_ci_low:.2f}, {r.f1_ci_high:.2f}]",
                                     "fpr": r.fpr, "fnr": r.fnr, "tp": r.tp, "fp": r.fp, "tn": r.tn, "fn": r.fn})
            summary_rows[-1]["alarmed_threats"] = f"{lt.first_alarm_s.notna().sum()}/{len(lt)}"
            summary_rows[-1]["median_lead_s"] = float(lt.lead_s.median()) if lt.lead_s.notna().any() else None
            summary_rows[-1]["warned_before_onset"] = int((lt.lead_s > 0).sum())
            summary_rows[-1]["safe_flights_ever_alarmed"] = f"{safe.first_alarm_s.notna().sum()}/{len(safe)}"
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(dirs["res"] / "summary_table.csv", index=False, lineterminator="\n")

    stats = labels.groupby("split").agg(scenarios=("threat", "size"), threat_fraction=("threat", "mean"),
                                        mean_speed_m_s=("mean_speed_m_s", "mean"), path_length_m=("path_length_m", "mean"),
                                        mean_altitude_m=("mean_altitude_m", "mean"))
    availability = {c: float(obs[c].observation_available.mean()) for c in CONDITIONS}
    errors = {}
    for c in ("O1", "O2", "O3"):
        merged = obs[c][obs[c].observation_available].merge(truth[["scenario_id", "t_s", "x_m", "y_m"]],
                                                            on=["scenario_id", "t_s"], suffixes=("", "_true"))
        e = np.hypot(merged.x_m - merged.x_m_true, merged.y_m - merged.y_m_true)
        errors[c] = {"median_m": float(np.median(e)), "p90_m": float(np.percentile(e, 90))}
    report = {
        "experiment_id": "experiment_02", "sizes": sizes, "seed": seed, "thresholds": thresholds,
        "m0_distance_m": M0_DISTANCE_M, "windows_s": WINDOWS, "dataset_stats": stats.round(3).reset_index().to_dict("records"),
        "observation_availability": availability, "acoustic_position_error": errors,
        "behaviour_counts": labels.groupby(["split", "behaviour"]).size().unstack(0).to_dict(),
        "python": platform.python_version(), "interpreter": sys.executable,
        "packages": {p: metadata.version(p) for p in ("numpy", "pandas", "scikit-learn", "matplotlib")},
        "config_sha256": hashlib.sha256((ROOT / "config/experiment_02.json").read_bytes()).hexdigest(),
        "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in
                          ("simulation/experiment_02.py", "simulation/acoustic_observation.py",
                           "experiments/run_experiment_02.py")},
        "runtime_s": round(time.time() - started, 1),
    }
    (dirs["res"] / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(stats)
        print("availability", availability)
        print("acoustic error", errors)
        print("thresholds", thresholds)
        print(summary.to_string(index=False))
        print(importance.to_string(index=False))
    print("runtime_s", report["runtime_s"])


if __name__ == "__main__":
    main()
