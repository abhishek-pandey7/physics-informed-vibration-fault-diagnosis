# Vibration fault diagnosis: decisions and how to improve on them

**Where we are (3 Dec):** 0.9891 public macro-F1, rank 4, from `submissions/02_gen_knock_trees.csv`. My estimate for the hidden 70% that decides the final ranking is about **0.987**.

**Best way to help:** build a *different* model (for example a CNN on the raw signal) and blend it with ours. Tuning the current one is unlikely to gain much. See [Ideas to try](#ideas-to-try).

Keep this within our team. Sharing code or predictions between teams means disqualification.

## Getting started

1. Unzip the official dataset into `data/`.
2. Copy `src/` and `cache/` from this project. The cached features save you about 4 minutes of GPU work.
3. Install `numpy pandas scipy scikit-learn lightgbm torch pyarrow` (I used Python 3.12).
4. Run from the project root:

```
python src/train.py submissions/NAME.csv          # cross-validate, train, write a submission
python src/train.py submissions/NAME.csv --fresh  # same, rebuilding all features from raw data (~10 min, needs an NVIDIA GPU)
```

**No NVIDIA GPU?** Change `dev='cuda'` to `dev='cpu'` near the top of `src/physfit.py` and `src/mlp.py`, and use the cached features.

A from-scratch rebuild gave exactly the same 10,000 labels as `02`.

| File | What it does |
|---|---|
| `src/physfit.py` | Finds each machine's true speed and drift, then measures its harmonics |
| `src/feats.py`, `ratiofeats.py`, `comb.py`, `knock.py` | Features |
| `src/genmodel.py` | The hidden-level model (explained below) |
| `src/blend.py`, `predict.py` | Final models and submission |
| `src/common.py` | Scoring and comparison tools |

## What the data is really like

Measured on the training data, not assumed.

- **The `rpm` column is off by about 0.4%, and speed drifts during the 1-second recording.** Correct for both before reading harmonics, especially high ones.
- **Every machine has a hidden vibration level, G.** A healthy machine's 1X equals G, and everything else is a fraction of it:

| Part of the signal | Size relative to G |
|---|---|
| 2X | 0.05-0.31 |
| 3X | 0-0.12 |
| Background noise | 0.12-0.40 (1.5 times that on `motor_base` sensors) |
| One process tone, on about 80% of machines | 0.13-0.70 |
| Electrical hum at 100 Hz, on about 59% of machines | up to 0.6 |

- **The process tone's position depends on machine type:** compressor 2-4X, conveyor 3-6X, pump 5-7X, fan 4-12X. On compressors and conveyors it can look like misalignment.
- **Imbalance** raises 1X to about 1.4-6.7 times G (typically 3.5).
- **Bearing knocks** ring at about 480-940 Hz and repeat at exactly the `bearings.csv` frequencies. These machines also run about 4 °C hotter.
- **About 1.1% of training labels are wrong.** Mistakes only happen between neighbours in this ring: healthy, imbalance, misalignment, looseness, bearing fault, back to healthy.
- Train and test look alike, with no duplicates or leaks.

## Decisions and why

"Real errors" are estimated errors per 20,000 machines after removing the effect of wrong labels.

| Decision | Why | Result |
|---|---|---|
| Read harmonics along the corrected speed | Plain FFT peaks smear at high harmonics | Starting point |
| Add ratios such as noise ÷ 1X | They reveal whether 1X is high *for this machine* | 701 → 599 disagreements with the given labels |
| Detect knocks by adding up exact fault-frequency lines | Finds faint faults the usual envelope spectrum misses | 599 → 555 disagreements (338 real errors) |
| Model G directly and measure the excess 1X | Most errors are healthy vs imbalance | 338 → 309 real errors |
| Add a matched filter for knocks | Sees fainter knocks | 309 → 300; removing it from the final model is worse (p = 0.03) |
| Blend a small LightGBM with ExtraTrees, equal weights | Different mistakes, nothing to overfit | 288 real errors (the final model) |
| ExtraTrees `min_samples_leaf` 3 → 1 (submission `03_et_leaf1.csv`, `src/predict3.py`) | Tuning search; smaller leaves were better on every check | 288 → 281 real errors, 7 fixed / 0 broken over 3 seeds (p = 0.016). Changes 5 of 10,000 test predictions. Public score 0.9883 (02: 0.9891): the few changed machines that fell in the public 30% went the wrong way, so `02` stays the best upload |
| `04_02_20seeds.csv`: `02`'s recipe averaged over 20 seeds instead of 5 (`src/predict_seeds.py`) | Less run-to-run randomness; same model | Changes 6 test predictions, all coin flips (02 had them at 0.45-0.51). Public 0.9888 |
| Keep a change only if a paired test gives p < 0.05 | Small score changes are mostly luck | Used for every feature change |
| No pseudo-labels, hand labels or simulated training data | Strict reading of "train only on the data provided" | - |

## What didn't help

| Tried | Result |
|---|---|
| Neural net on the same features | 367 real errors alone; no gain in the blend |
| Removing suspect training labels | No real difference (p = 0.78) |
| Second version of the knock detector | No gain (p = 0.52) |
| Heavier regularisation in LightGBM; 5 other LightGBM settings (`src/tune.py`) | All slightly worse than the `02` setting |
| CNN on the signal folded at each bearing's fault period (`src/foldnet.py`) | No gain: 110 bearing-vs-healthy errors with it, 105 without |
| Likelihood model for weak misalignment (`src/misalign.py`) | No difference: 24 machines fixed, 25 broken |
| CNN on the whole order spectrum + envelope spectrum (`src/specnet.py`) | 790 real errors alone; a 25% blend made `02` worse (fixed 26, broke 47) |
| Tuning per-class decision thresholds for macro-F1 (Lipton 2014) | No gain on held-out rows; argmax is already near-optimal |
| Correcting predictions for label noise (Patrini 2017) | Changed 1 prediction |
| CatBoost, XGBoost, slower LightGBM, added to the blend (`src/screen.py`) | No gain on seed 0 (p = 0.22 to 1.0) |
| Hum-collision fix + hard-bound features + exact likelihood + DC offset, all together (`v2/`) | No gain over 3 seeds: 36 machines fixed, 36 broken (290 vs 288 real errors) |
| Stacking: logistic-regression meta-model over up to 12 sets of out-of-fold predictions | 279-301 real errors depending on the set; fixed and broken roughly cancel (best p = 0.155, not robust to the model set) |
| Hidden information in the raw residual spectrum (healthy vs imbalance) | AUC 0.52-0.54: nothing beyond the 1X level already used |
| Residual spectrum as an extra hidden-level measure (with 1X included) | Pair errors 230 → 245: no extra component |
| Healthy-vs-imbalance specialist re-splitting the 5-class probabilities (`src/special.py`, fold-safe) | 29 fixed, 30 broken |
| Low-frequency fault lines (k × fault frequency below the ringing band, `src/lowcomb.py`) | AUC 0.993 on clear faults but 0.60 on the missed ones; in the model 9 fixed, 17 broken |
| Test set generated differently from train? | No: borderline share 6.95% vs 7.08%, same class pairs, same severity and feature distributions |
| MiniRocket on raw and per-revolution signals (`src/rocket.py`, `src/rocket_eval.py`) | 8.9% real errors alone; stacked with lgb7+et no gain (296-298 vs 288) |
| Self-training: pseudo-label held-out + test rows, retrain (`src/selftrain.py`, fold-safe) | Seed 0 hinted +6, but over 3 seeds no gain: ≥0.95 hard labels 8 fixed / 10 broken; ≥0.7 weighted 11 / 12 |
| Search for unused components in healthy machines: other fixed-frequency lines, non-integer-order lines, tone 2nd harmonics | None: residual is flat noise (largest median bin 1.14x noise); no tone harmonics |
| Spectral kurtosis / kurtogram band selection for faint bearing faults | AUC about 0.5 on the faint cases: the knocks are too weak to make any band impulsive |

## Checked for leaks (3 Dec, after two teams showed 1.0000): none found

| Possible leak | Result |
|---|---|
| Machine ID digits, ID number modulo 2-59 | No link to the label (mutual information ≤ 0.007, label entropy 1.58) |
| Row order (train) and predicted-label order (test) | Random |
| Same machine in train and test (all metadata equal) | 0 matches |
| Noise shared between records | Closest test-train residual correlation is typically 0.09 (independent); maximum 0.79, not a copy |
| Noise regenerated from ID or row number (numpy seeds) | Chance-level correlation |
| File headers, CSV number formats | Nothing |
| Absolute phase of harmonics; speed error and drift by class | Random / identical across classes |
| Anything other than 1X separating healthy from imbalance | No: a model without any 1X information scores AUC 0.50 |
| Signal DC offset | Pure measurement noise for healthy machines; bearing knocks push it negative (median z = −3.3), weak on the faint misses (AUC 0.59). Not yet used as a feature |

## Where the remaining errors are

| Confusion | Real errors per 20,000 (approx.) | Can it be fixed? |
|---|---|---|
| Healthy vs imbalance | 190 | Probably not. Missed cases have 1X only about 1.3 times G, inside the healthy range, and I found no unused signal that separates them |
| Faint bearing faults | 50 | Maybe. Most are on `motor_base` sensors |
| Weak misalignment | 35 | Probably not. A dedicated model for it didn't help |
| Other | 15 | - |

## Ideas to try

1. **A 1D-CNN on the raw signal** (for example WDCNN: wide first-layer kernels). Not tried. The two spectrum CNNs I tried were much weaker than the trees, so expect this to be hard.
2. **Your own features and model, built without copying ours,** then blended.
3. **Better detection of faint bearing faults** on `motor_base` sensors.

To check whether your model helps, use the same folds: `StratifiedKFold(5, shuffle=True, random_state=s)` for s = 0, 1, 2. Average the three sets of out-of-fold probabilities into a 20,000 × 5 array, with columns in the order of `LABELS` in `common.py`. Then run this from the project root:

```python
import sys; sys.path.insert(0, 'src')
from common import *

df, y = load_y()
ours   = np.load('cache/oof_final.npy')
theirs = np.load('your_oof.npy')
blend  = (ours + theirs) / 2

print(clean_f1(y, blend.argmax(1)))        # estimated clean F1, label-noise rate, real errors
paired(y, ours, blend, 'blend vs ours')    # want p < 0.05 and more fixed than broke
```

Our test-set probabilities are in `cache/test_02_gen_knock_trees.npy`, so you can blend yours with them for a submission.

## Scores and uploads

- **Small leaderboard gaps are mostly luck.** The public score covers 3,000 machines and can move by about ±0.0035 by chance. I predicted 0.9874 for `02` and it scored 0.9891.
- **Trust cross-validation over the leaderboard.**
- **Don't upload weaker versions.** The final ranking uses our best *public* upload, so a lucky weak file could become our final entry.
- Uploads close Sat 5 Dec, 10:00 AM IST.

## How sure I am

- The "clean" scores assume wrong labels are equally likely between all neighbours in the ring. The leaderboard result fits that, but doesn't prove it.
- I compared several versions on the same folds, so the final estimate may be slightly optimistic.
