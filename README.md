# Physics-informed vibration fault diagnosis for industrial machines

A machine-learning model that listens to one second of a machine's vibration and diagnoses it as
**healthy**, **imbalance**, **misalignment**, **bearing fault** or **looseness**.

Public leaderboard macro-F1: **0.9891**.

## Approach

1. **Speed tracking.** The tachometer is off by about 0.4% and the speed drifts within each record, so the true speed and drift are fitted per machine, then 0.5X-14X harmonics and the 50/100 Hz hum are measured along that speed curve.
2. **The hidden machine level.** For a healthy machine every component (2X, 3X, noise, process tone, hum) is 1X times a uniform draw with fixed limits. That lets the model estimate each machine's normal level and judge whether 1X is raised (imbalance) or 2X/3X are (misalignment), via hard bounds and a likelihood ratio.
3. **Bearing knocks.** Phase-coherent comb and matched-filter detectors at the bearing fault frequencies (from `bearings.csv`), plus envelope-spectrum features.
4. **Model.** LightGBM + ExtraTrees, equal-weight blend, 5 seeds; fold-safe likelihood features.

Every design decision, every experiment that did not help, and the leak checks are written up in [`decisions.md`](decisions.md).

## Layout

| Path | What it is |
|---|---|
| `src/` | Pipeline: `physfit.py` (speed and harmonic fit), feature modules, `genmodel.py` (hidden-level likelihood), `blend.py` / `predict.py` (models, submission), plus experiment scripts |
| `analysis/` | Exploratory analysis scripts, numbered in the order they were run |
| `v2/src/` | Variant with the hum-collision fix (tested, no gain) |
| `submissions/` | Submitted predictions (`02_gen_knock_trees.csv` is the final entry) |
| `decisions.md` | Decision log and results |

## Running

The competition data is not included. Unzip it into `data/`, then from the project root:

```
pip install -r requirements.txt
python src/train.py submissions/NAME.csv --fresh   # build features (~10 min, NVIDIA GPU), cross-validate, write a submission
```

Without an NVIDIA GPU, set `dev='cpu'` in `src/physfit.py` and `src/mlp.py`.
