"""Experiment 02 add-on: threshold sweeps (D_th, tau), relative FPR reduction (Eq. 8),
paired McNemar tests M1 vs M2, and compact paper figures.

Run after experiments.run_experiment_02, from the EWRF root:
    python -B -m experiments.exp02_thresholds_and_figures

Re-fits M1/M2 on the saved training features with the same seed and parameters,
then checks that the thresholds and test F1 values reproduce the main run.
Test data are used only for evaluation.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from experiments.run_experiment_02 import CONDITIONS, FEATURES, fit_rf, metrics, tune_threshold
from simulation.experiment_02 import generate_scenario, load_config, object_footprint, sensor_grid

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "experiment_02"
FIG = ROOT / "figures" / "experiment_02" / "paper"
D_TH = [75, 150, 300, 500]
TAUS = [0.5, 0.7, 0.9]
WINDOWS = [60, 120, 240]
NAMES = {"O0": "O0: ideal track", "O1": "O1: dense acoustic (80 sensors)",
         "O2": "O2: base acoustic (17 sensors)", "O3": "O3: O2 + failed sensor"}


def first_alarm_stats(test, alarm_col, onset):
    """Anytime operation on the 10 s grid: lead time for threats, any alarm on safe flights."""
    leads, safe_alarmed, n_safe, threats_alarmed, n_threat = [], 0, 0, 0, 0
    for sid, g in test.sort_values("window_s").groupby("scenario_id"):
        alarms = g.loc[g[alarm_col] == 1, "window_s"]
        if g["threat"].iloc[0] == 1:
            n_threat += 1
            if len(alarms):
                threats_alarmed += 1
                leads.append(onset[sid] - alarms.iloc[0])
        else:
            n_safe += 1
            safe_alarmed += int(len(alarms) > 0)
    leads = np.array(leads, float)
    return {"threats_alarmed": threats_alarmed, "n_threat": n_threat,
            "warned_before_onset": int((leads > 0).sum()),
            "median_lead_s": float(np.median(leads)) if len(leads) else np.nan,
            "safe_alarmed": safe_alarmed, "n_safe": n_safe,
            "safe_alarm_rate": safe_alarmed / n_safe}


def mcnemar(y, a, b):
    """Exact McNemar test on paired correctness of two classifiers."""
    ca, cb = a == y, b == y
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, float(p)


def main():
    config = load_config()
    seed = config["random_seed"]
    feats = pd.read_csv(RES.parent.parent / "datasets/processed/experiment_02/features.csv")
    labels = pd.read_csv(ROOT / "datasets/ground_truth/experiment_02/labels.csv")
    onset = labels.set_index("scenario_id")["onset_s"].to_dict()
    report = json.loads((RES / "report.json").read_text(encoding="utf-8"))
    part = lambda c, s: feats[(feats.condition == c) & (feats.split == s)]

    models = {"M1": fit_rf(part("O0", "training"), seed), "M2": fit_rf(part("O2", "training"), seed)}
    tuned = {"M1": tune_threshold(models["M1"], part("O0", "validation")),
             "M2": tune_threshold(models["M2"], part("O2", "validation"))}
    for m in tuned:
        assert abs(tuned[m] - report["thresholds"][m]) < 1e-9, "threshold does not reproduce main run"

    rows, ops, tests = [], [], []
    main_table = pd.read_csv(RES / "metrics_by_window.csv")
    for c in CONDITIONS:
        test = part(c, "testing").copy()
        test["p_M1"] = models["M1"].predict_proba(test[FEATURES])[:, 1]
        test["p_M2"] = models["M2"].predict_proba(test[FEATURES])[:, 1]
        variants = {f"M0 D={d} m": (test["d_min"] <= d).astype(int) for d in D_TH}
        for m in ("M1", "M2"):
            for tau in TAUS + [tuned[m]]:
                label = f"{m} tau={tau:.2f}" + (" (val.)" if tau == tuned[m] else "")
                variants[label] = (test[f"p_{m}"] >= tau).astype(int)
        for name, alarm in variants.items():
            test["alarm"] = alarm.to_numpy()
            for w in WINDOWS:
                f = test[test.window_s == w]
                rows.append({"condition": c, "variant": name, "window_s": w,
                             **metrics(f["threat"].to_numpy(), f["alarm"].to_numpy())})
            ops.append({"condition": c, "variant": name, **first_alarm_stats(test, "alarm", onset)})
        # reproduction check against the main run (validation-tuned thresholds)
        for m in ("M1", "M2"):
            f = test[test.window_s == 240]
            ours = metrics(f["threat"].to_numpy(), (f[f"p_{m}"] >= tuned[m]).astype(int).to_numpy())["f1"]
            ref = main_table[(main_table.condition == c) & (main_table.method == m) & (main_table.window_s == 240)].f1.iloc[0]
            assert abs(ours - ref) < 1e-12, f"F1 does not reproduce for {m} {c}"
        for w in WINDOWS:
            f = test[test.window_s == w]
            y = f["threat"].to_numpy()
            n01, n10, p = mcnemar(y, (f["p_M1"] >= tuned["M1"]).astype(int).to_numpy(),
                                  (f["p_M2"] >= tuned["M2"]).astype(int).to_numpy())
            tests.append({"condition": c, "window_s": w, "M1_right_M2_wrong": n01,
                          "M2_right_M1_wrong": n10, "p_value": p})
    sweep, ops, tests = pd.DataFrame(rows), pd.DataFrame(ops), pd.DataFrame(tests)
    sweep.to_csv(RES / "threshold_sweep.csv", index=False, lineterminator="\n")
    ops.to_csv(RES / "operational_alarms.csv", index=False, lineterminator="\n")
    tests.to_csv(RES / "mcnemar_M1_vs_M2.csv", index=False, lineterminator="\n")

    # Eq. (8): relative FPR reduction of AI (tau = 0.7) vs distance warning D_th = 500 m
    eq8 = []
    for c in CONDITIONS:
        for w in WINDOWS:
            base = sweep[(sweep.condition == c) & (sweep.variant == "M0 D=500 m") & (sweep.window_s == w)].fpr.iloc[0]
            for m in ("M1", "M2"):
                ai = sweep[(sweep.condition == c) & (sweep.variant == f"{m} tau=0.70") & (sweep.window_s == w)].fpr.iloc[0]
                eq8.append({"condition": c, "window_s": w, "method": m, "FPR_D500": base, "FPR_AI_tau07": ai,
                            "E_percent": 100 * (base - ai) / base if base > 0 else np.nan})
    eq8 = pd.DataFrame(eq8)
    eq8.to_csv(RES / "eq8_fpr_reduction.csv", index=False, lineterminator="\n")

    # ---------------- paper figures (compact, readable in greyscale)
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7.5})
    style = {"M0": ("0.45", "s", "--"), "M1": ("tab:blue", "o", "-"), "M2": ("tab:red", "^", "-")}
    label = {"M0": r"M0: distance, $D_{th}$=75 m", "M1": "M1: RF trained on ideal tracks",
             "M2": "M2: RF trained on acoustic data"}
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    for ax, c in zip(axes, CONDITIONS):
        for m in ("M0", "M1", "M2"):
            r = main_table[(main_table.condition == c) & (main_table.method == m)]
            col, mk, ls = style[m]
            ax.plot(r.window_s, r.f1, ls, color=col, marker=mk, ms=3, lw=1.3, markevery=3, label=label[m])
        ax.set_title(NAMES[c])
        ax.set_xlabel("Observation window (s)")
        ax.grid(alpha=0.3)
        ax.set_xlim(0, 245)
    axes[0].set_ylabel("F1-score (test)")
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_f1_vs_window.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3), sharey=True)
    for ax, c in zip(axes, ("O0", "O2")):
        o = ops[ops.condition == c]
        for m, keys in (("M0", [f"M0 D={d} m" for d in D_TH]), ("M1", [f"M1 tau={t:.2f}" for t in TAUS]),
                        ("M2", [f"M2 tau={t:.2f}" for t in TAUS])):
            sel = o.set_index("variant").loc[keys]
            col, mk, ls = style[m]
            ax.plot(sel.safe_alarm_rate * 100, sel.median_lead_s, ls, color=col, marker=mk, ms=5, lw=1.2,
                    label={"M0": r"M0, $D_{th}$ = 75/150/300/500 m", "M1": r"M1, $\tau$ = 0.5/0.7/0.9",
                           "M2": r"M2, $\tau$ = 0.5/0.7/0.9"}[m])
            for k, (x, yv) in zip(keys, zip(sel.safe_alarm_rate * 100, sel.median_lead_s)):
                ax.annotate(k.split("=")[1].replace(" m", ""), (x, yv), xytext=(3, 3), textcoords="offset points", fontsize=6.5)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(NAMES[c])
        ax.set_xlabel("Safe flights with at least one alarm (%)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Median warning lead time (s)")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_lead_time_vs_false_alarms.png", dpi=300)
    plt.close(fig)

    # Fig. 5: one threatening test flight under O0 / O1 / O2 (schematic, no map background)
    footprint = object_footprint(config)
    test_labels = labels[(labels.split == "testing") & (labels.threat == 1)]
    pick = test_labels[test_labels.behaviour == "deceptive_approach"].iloc[0]
    s = generate_scenario(config, 2, int(pick.scenario_id.split("_")[-1]))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    px, py = config["research_area"]["perimeter_m"]["x"], config["research_area"]["perimeter_m"]["y"]
    rule = config["threat_rule"]
    for ax, c in zip(axes, ("O0", "O1", "O2")):
        ax.plot([px[0], px[1], px[1], px[0], px[0]], [py[0], py[0], py[1], py[1], py[0]], color="goldenrod", lw=1.5)
        ax.fill(footprint[:, 0], footprint[:, 1], color="black")
        cx, cy = footprint[:-1].mean(0)
        for r_, ls in ((rule["near_zone_m"], "-"), (rule["loiter_zone_m"], ":")):
            ax.add_patch(plt.Circle((cx, cy), r_, fill=False, color="red", ls=ls, lw=1))
        tr = s["truth"]
        if c == "O0":
            sc = ax.scatter(tr[:, 0], tr[:, 1], c=s["times"], cmap="viridis", s=4)
            title = "O0: ideal track\nobserved 241/241 s, exact position"
        else:
            sensors, _, est = s["observations"][c]
            for sn in sensors:
                ax.plot(sn["x_m"], sn["y_m"], "^" if sn["present"] else "x", color="green" if sn["present"] else "gray", ms=3.5)
            ax.plot(tr[:, 0], tr[:, 1], color="0.6", lw=0.8)
            ok = np.isfinite(est[:, 0])
            ax.scatter(est[ok, 0], est[ok, 1], c=s["times"][ok], cmap="viridis", s=12, edgecolor="black", lw=0.3,
                       vmin=0, vmax=240)
            err = np.median(np.linalg.norm(est[ok] - tr[ok, :2], axis=1))
            title = f"{NAMES[c]}\nheard {ok.sum()}/241 s, median error {err:.0f} m"
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(px[0] - 150, px[1] + 50)
        ax.set_ylim(py[0] - 50, py[1] + 250)
        ax.set_xlabel("East (m)")
    axes[0].set_ylabel("North (m)")
    fig.colorbar(sc, ax=axes, shrink=0.8, label="Time (s)")
    fig.savefig(FIG / "fig5_observation_conditions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---------------- compact console summary
    pd.set_option("display.width", 200)
    print("reproduced thresholds", tuned)
    sel = ops[ops.condition.isin(["O0", "O2", "O3"])][["condition", "variant", "threats_alarmed", "warned_before_onset",
                                                         "median_lead_s", "safe_alarmed"]]
    print(sel.to_string(index=False))
    print(eq8[eq8.window_s.isin([120, 240])].round(3).to_string(index=False))
    print(tests.round(4).to_string(index=False))
    s240 = sweep[(sweep.window_s == 240) & sweep.condition.isin(["O0", "O2"])][["condition", "variant", "f1", "fpr", "fnr"]]
    print(s240.round(3).to_string(index=False))
    print("example flight for Fig. 5:", pick.scenario_id)


if __name__ == "__main__":
    main()
