# Gain-Guided Active Tactile Acquisition for Multimodal Surface Attribute Classification

**Main study · multilabel classification and selective acquisition on real robot contacts**

Given an RGB view of a surface, predict ten tactile descriptors. If a probe can visit only a fraction of the sites, estimate the reduction in squared probability error that an additional DIGIT image might provide. This repository evaluates offline decisions on recorded pairs. It does not estimate force coefficients or demonstrate a live haptic device.

[Data table](SSVTP_features.csv) · [Policy code](hybrid.py) · [Predictions](blend_predictions.csv) · [Paired intervals](blend_ci.csv) · [Holdout](holdout.csv)

![Budget and paired differences](budget.png)

## Findings

Five blocked folds on 4,537 records, using groups of 50 consecutive image IDs as a proxy for local dependence. These are not verified object identities.

| Model | Macro AP | Brier loss |
|---|---:|---:|
| RGB CNN ensemble | .3557 | .13482 |
| Tactile CNN ensemble | .3516 | .13280 |
| CNN probability average | .3990 | .12904 |
| Extra Trees, both modalities | .4127 | .12821 |
| RGB tree and CNN blend | .3843 | .13120 |
| Full tree and CNN blend | .4303 | .12697 |

At a 25% query budget the Vector policy gives .129219 Brier loss versus .130142 for expected random selection. The paired block bootstrap interval for the reduction is [.000456, .001387]. The simpler NoGap variant is slightly better at this budget. The exploratory comparison does not establish that the added disagreement features are necessary. The 46 release test pairs are a small secondary check.

## Data and attribution

Derived from [TVL, Zenodo 10608283](https://doi.org/10.5281/zenodo.10608283), specifically the SSVTP subset collected by Kerr et al. and described by [Fu et al.](https://arxiv.org/abs/2402.13232). See [original work](https://arxiv.org/abs/2209.13042). Use the original source for images and applicable terms. No original images or free-text captions are redistributed.

SSVTP_features.csv contains image ID, ten caption-mention indicators, then v0–v57 (RGB) and t0–t57 (touch). For each R, G, B and gray channel, columns 0–27 give percentiles 5/25/50/75/95, mean and population SD. Columns 28–57 give mean, SD and 90th percentile of absolute vertical then horizontal differences after block averaging at scales 1/2/4/8/16. IDs are for splitting only. A zero label denotes an unmentioned word. Features are rounded for CSV export.

## Reproduce

Work from the folder containing this README. For a quick independent check, install numpy, pandas and matplotlib, then run:

    python verify.py
    python figures.py

For full training use a clean Python 3.10 environment. Install a suitable PyTorch build (tested on 2.7.1+cu118), then run pip install -r requirements_tvl.txt. Download ssvtp.zip (MD5 06d223e64e5ce5548345d76fe74c82c1) from Zenodo and extract it. Replace DATA with the folder containing train_clean.csv and test.csv.

    python prepare.py DATA
    python train.py
    python baselines.py
    python export_data.py
    python audit.py
    python evaluate.py
    python stress.py
    python hybrid.py
    python holdout.py DATA
    python figures.py
    python verify.py

Run each command to completion before the next. Training skips existing fold archives. Start in a fresh directory to refit. CUDA kernels and library versions can change results slightly. The test run uses common.py to reuse the same feature and network design. No test captions are input to the estimators.

## Audit trail

- seeds.csv contains validation curves, timing and fold diagnostics. metrics.csv and ap.csv contain classification metrics. thresholds.csv stores per-label validation thresholds.
- search.csv contains 300 Optuna trials. settings.csv stores the selected weights and temperatures. routes.csv and predictions.csv cover the CNN study. mismatch.csv is the pairing stress test.
- blend.csv, blend_routes.csv, blend_predictions.csv and blend_ci.csv cover the follow-up. Gain equals RGB loss minus full loss. Vector and Global use per-label and scalar regression targets, respectively. NoGap omits cross-model gaps. Oracle uses test labels and is unattainable. Random loss is analytic, so random AP is intentionally blank. Intervals condition on fitted models and fixed selections.
- Classifiers and selectors use separate inputs. Only RGB information is available for ranking. At inference a selected record switches to the multimodal prediction.

## Supplement · simulated 3D shape completion

The earlier synthetic study is separate from the real-image experiment. In a separate Python 3.12 environment use requirements.txt and run run.py, adaptive.py, mining.py, summary.py, plots.py, export.py and demo.py in order. shapes.csv and data.npz contain 808 simulated objects. Open demo.html locally for mesh replay and OBJ export. Do not pool the synthetic and real scores.
