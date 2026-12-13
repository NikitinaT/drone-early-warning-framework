# Early Warning Research Framework (EWRF): Experiment 02

Code and configuration for the experiment in:

> T. Nikitina, V. Kharchenko, O. Morozova. *AI-Assisted Drone Early Warning for University Campuses: A Digital Twin-Based Framework.* MIDI 2026, paper 8963.

This release is **frozen** at the version used for the camera-ready paper.

## What the experiment does

The experiment compares distance-based and AI-based early warning of UAV threats to one protected university building under ideal and low-cost acoustic sensing.

- **Flights:** 1,500 synthetic UAV flights (training 1,000 / validation 200 / test 300). Each flight lasts 240 s at 1 Hz, starts outside the sensed 800 m × 640 m area, and follows one of 8 behaviours. Kinematics are consistent with the DEWS statistics.
- **Sensing conditions (paired, same flights):**
  - O0: ideal track;
  - O1: dense acoustic network (80 detectors);
  - O2: base acoustic network (17 detectors with gaps);
  - O3: O2 with the detector next to the building failed.

  Each acoustic detector hears the UAV within a 100 m slant range (P_d = 0.9, P_fa = 0.003 per second). The position estimate is the centroid of the reporting detectors and has no altitude.
- **Threat label:** computed from the true 3D trajectory only. A flight is a threat if it enters the 75 m zone around the building at ≤ 80 m altitude, or stays within 150 m for ≥ 30 consecutive seconds.
- **Methods:**
  - M0: distance rule (75 m; 150–500 m in the sensitivity analysis);
  - M1: Random Forest trained on ideal tracks;
  - M2: Random Forest trained on acoustic data (O2).

  Both Random Forests use 14 causal features.
- **Metrics:** precision, recall, F1, FPR, FNR, confusion matrices, warning lead time, bootstrap confidence intervals, and a McNemar test (M1 vs M2).

## Anonymisation

The real experiment was geo-referenced to an area of Kharkiv, Ukraine. In this release:
- the geographic anchor (latitude/longitude) is **removed**;
- the protected building's footprint is given **only in local metres** (`config/experiment_02.json`, `footprint_local_m`);
- the building's identity is withheld.

The local geometry is identical to the one used in the paper, so the results are reproduced exactly. Verified: labels, threat onsets, and acoustic observations of all 300 test flights match the original run.

## Repository layout

| Path | Content |
| --- | --- |
| `config/experiment_02.json` | Frozen parameters: area, building footprint (local m), sensor networks, threat rule, acoustic model, seed |
| `simulation/experiment_02.py` | Trajectory generator, threat labelling, acoustic observation model |
| `simulation/acoustic_observation.py` | Generic acoustic detection/centroid model |
| `experiments/run_experiment_02.py` | Full pipeline: data generation, features, training, evaluation, figures, report |
| `experiments/exp02_thresholds_and_figures.py` | Threshold sweep (D_th, τ), FPR reduction, McNemar tests, paper figures |
| `tests/test_experiment_02.py` | Unit tests (geometry, threat rule, reproducibility, causal features) |
| `notebooks/Experiment02_explained.ipynb` | Step-by-step explanation with plots |
| `figures/` | Figures used in the paper |

## How to run

Requires Python 3.10 with numpy, pandas, scikit-learn, matplotlib, and scipy (see `requirements.txt`). Run from the repository root:

```bash
python -B -m unittest discover -s tests -p "test_*.py" -v
python -B -m experiments.run_experiment_02                  # full run, ~4-5 min
python -B -m experiments.exp02_thresholds_and_figures       # thresholds, McNemar, paper figures
```

Quick demo with fewer flights:

```bash
python -B -m experiments.run_experiment_02 --output-root .cache/demo --sizes 60 20 30
```

Outputs are written to `datasets/`, `results/experiment_02/`, and `figures/experiment_02/`. They are not tracked in Git.

## Limitations

Trajectories and sensors are synthetic, the acoustic model is simplified with assumed parameters, there is one protected building, and altitude is not used as a feature. The results therefore describe relative robustness, not operational accuracy.

## Data and map attribution

- The building footprint was derived from OpenStreetMap data, © OpenStreetMap contributors, available under the Open Database License (ODbL).
- The Digital Twin screenshots (`figures/dt_*.png`) were made with CesiumJS and Cesium ion. Satellite imagery is provided through Cesium ion by the providers listed in its data attribution; 3D buildings © OpenStreetMap contributors (Cesium OSM Buildings, ODbL).
- Kinematic parameters of the synthetic flights follow the published statistics of the Drone Early Warning System (DEWS): T. Deb et al., IEEE Intelligent Systems 40(4), 8–18 (2025), doi:10.1109/MIS.2025.3540003.
