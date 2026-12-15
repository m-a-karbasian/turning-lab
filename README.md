# Turning Lab

[![License: MIT](https://img.shields.io/badge/License-MIT-08756d.svg)](LICENSE)

**[Open the interactive dashboard](https://m-a-karbasian.github.io/turning-lab/)** · Runs in your browser without installation.

**How much material can a turning process remove while keeping predicted surface roughness below a target?** This Python study connects an interpretable roughness model to a two-objective search. The interactive dashboard lets you inspect the trade-off, select a candidate and export the front.

![Turning Lab interactive dashboard with roughness response and Pareto trade-off](dashboard/preview.png)

## Try the demo

[Launch Turning Lab on GitHub Pages](https://m-a-karbasian.github.io/turning-lab/) or download the repository and open [index.html](index.html) locally for offline use.

1. Change the feed and compare the geometric estimate with the fitted prediction.
2. Set a mean Ra limit of **1.60 µm** and press **Find & load**. The saved run returns **129.60 cm³/min** among rounded candidates.
3. Select a Pareto point to inspect its four inputs. Switch from SHAP to sensitivity to compare global attribution with small local changes.

This is a simulation study. A low predicted mean does not guarantee a tolerance. The search excludes power, workholding, stability, wear, material and tool availability. Do not transfer settings to a machine.

## Reproduce the results

Tested with Python 3.12 and NumPy 2.3.5. Run from the repository root in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m turning.study
python -m unittest discover -s tests -v
```

The study regenerates the CSV and JSON outputs in [results](results/) and builds the offline dashboard from [the template](dashboard/template.html). The preview image is a screenshot of the reference run. Numerical results can vary slightly across platforms.

For an **optional ninth model**, install the official package and rerun:

```sh
python -m pip install xgboost
python -m turning.study --xgboost
```

The saved benchmark uses only NumPy. The optional XGBoost path was not executed for this release. The L2 boosted trees below use a separate NumPy implementation.

## Synthetic benchmark

1,200 new observations, with disjoint partitions for fitting (720), validation (180), interval calibration (120) and final testing (180). The browser uses the hybrid by design because its coefficients can be evaluated directly in JavaScript. Full validation and test scores are in [metrics.json](results/metrics.json).

| Model | Test R² | RMSE (µm) | MAE (µm) |
|---|---:|---:|---:|
| Physics-informed hybrid | 0.9909 | 0.1458 | 0.0972 |
| Neural network, 12–8 | 0.9857 | 0.1822 | 0.1103 |
| RBF support vector regression | 0.9852 | 0.1854 | 0.1211 |
| L2 boosted trees | 0.9795 | 0.2185 | 0.1374 |
| Quadratic regression | 0.9793 | 0.2193 | 0.1631 |
| Random forest | 0.9742 | 0.2451 | 0.1471 |
| Geometric estimate | 0.8546 | 0.5816 | 0.4395 |
| Linear regression | 0.8509 | 0.5891 | 0.4424 |

The hybrid reduces RMSE by about 75% relative to the geometric estimate. Both the generator and hybrid use the same feed-squared over radius relationship. This structural advantage helps explain its ranking. One fixed holdout cannot establish a universal winner.

## What changes on measured data?

A separate [grey cast iron case study](data/README.md) uses 18 published averages. A linear fit trained on speed, feed and nose radius scored **0.0623 µm RMSE** across nine held-out feed/radius pairs. The ideal geometric estimate scored **1.0925 µm RMSE** and systematically underestimated roughness. This highlights an important limitation of geometry alone.

The small experiment has no row-level depth field. It cannot validate the four-input simulator. Its averages also hide variation between individual measurements. See [out-of-fold predictions](results/iron_predictions.csv).

## Engineering notes

- [Models and simulator](turning/models.py) — explicit feature engineering, NumPy estimators and an optional XGBoost adapter.
- [Experimental pipeline](turning/study.py) — held-out evaluation, conformal calibration, exact four-feature interventional SHAP and grouped validation.
- [NSGA-II](turning/search.py) — nondominated sorting, crowding distance, tournament selection and elitist survival.
- [Method and assumptions](METHODS.md) — equations, units, solver settings and limitations.
- [Tests](tests/test_lab.py) — numerical checks, split integrity and optimizer invariants.

## Origin and attribution

The original software and documentation are licensed under the [MIT License](LICENSE). The third-party experimental measurements retain their separate CC BY 4.0 license.

This independent implementation grew out of a mechanical engineering assignment on backpropagation and train/test splits at the University of Isfahan. The course workbook, instructor code and handout are excluded. The simulation was implemented anew with a different response law, noise level and sample count.

The experimental table is adapted from El Rayes et al. (2023), [Metals 13(6), 1098](https://doi.org/10.3390/met13061098), Table 9, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [data credits](data/README.md) for transformations and author names.
