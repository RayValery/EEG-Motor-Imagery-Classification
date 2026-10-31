# Cross-subject EEG classification of left- vs right-hand movement and motor imagery

How well can one compact CNN (EEGNet) decode left- vs right-hand intentions from EEG
in **people it has never seen**? This project trains EEGNet on 80 subjects of the
PhysioNet EEG Motor Movement/Imagery dataset and evaluates it on 14 completely held-out
subjects, with no calibration data from the test subjects.

**Result:** 71.0% accuracy on unseen subjects (95% CI 68.3–73.5%, Cohen's κ = 0.42),
with a 2,850-parameter model. Decoding imagined movement works as well as executed
movement (70.7% vs 71.2%). Performance varies a lot between people (49%–96%),
which points to subject adaptation as the next step.

---

## 1. Question

Motor-imagery brain–computer interfaces (BCIs) normally need a calibration session
for every new user. A model that works out of the box on new users would remove that
step. The questions here are:

1. What accuracy does EEGNet reach on **subjects that were never seen in training**?
2. Is imagined movement harder to decode than executed movement?
3. How much does performance vary between individual users?

## 2. Data

[PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/)
(Schalk et al., 2004; Goldberger et al., 2000): 109 subjects, 64 EEG channels, 160 Hz.

| Runs | Task | Used here |
|---|---|---|
| 3, 7, 11 | Open/close the **left or right fist** (executed movement) | yes |
| 4, 8, 12 | **Imagine** opening/closing the left or right fist | yes |
| others | baseline, both fists / both feet | no |

Each run has about 15 cues (T1 = left, T2 = right), so a subject contributes ~90 trials.
Both executed and imagined runs are used for training. Results are reported separately
for each run type.

## 3. Method

```mermaid
flowchart LR
    A[EDF recordings<br/>runs 3,4,7,8,11,12] --> B[Resample to 160 Hz<br/>S088, S092, S100 are 128 Hz]
    B --> C[Band-pass 8–30 Hz<br/>zero-phase FIR, mu + beta]
    C --> D[Epoch 0–4 s after cue<br/>64 ch × 641 samples]
    D --> E[Standardise<br/>scaler fit on train subjects only]
    E --> F[EEGNet<br/>2,850 parameters]
    F --> G[Left / right]
```

**Subject-wise split.** No subject's data appears in more than one set, so the test
score measures generalisation to new people rather than to new trials of known people.

| Set | Subjects | Trials |
|---|---|---|
| Train | S001–S080 (80) | 7,157 |
| Validation (early stopping, model selection) | S081–S095 (15) | 1,405 |
| Test (touched once, at the end) | S096–S109 (14) | 1,233 |

**Preprocessing** ([`src/preprocessing.py`](src/preprocessing.py)). Each run is band-pass
filtered to 8–30 Hz, which covers the sensorimotor mu and beta rhythms whose
desynchronisation over the contralateral motor cortex marks hand movement and imagery.
Epochs cover 0–4 s after the cue. Three subjects recorded at 128 Hz are resampled to
160 Hz instead of being dropped. A `StandardScaler` is fitted on the training subjects
only and applied unchanged to validation and test.

**Model** ([`src/models.py`](src/models.py)). EEGNet (Lawhern et al., 2018), with
F1 = 8 temporal filters (kernel 64 samples = 0.4 s), D = 2 spatial filters per temporal
filter, F2 = 16 separable filters, dropout 0.5 and max-norm constraints. The temporal →
depthwise-spatial structure mirrors the classical filter-bank + CSP pipeline, with
2,850 trainable parameters.

**Training** ([`src/train.py`](src/train.py)). Adam (lr 1e-3, halved after 15 epochs
without val-loss improvement), batch size 16, up to 200 epochs, early stopping on
validation accuracy (patience 30), keeping the best validation checkpoint. Seed 42.

## 4. Results

All numbers come from [`results/metrics.json`](results/metrics.json) and
[`results/per_subject.csv`](results/per_subject.csv), produced by
`python -m src.main --mode test`.

| Metric (14 unseen test subjects) | Value |
|---|---|
| Accuracy | **71.0%** (95% CI 68.3–73.5%) |
| Cohen's κ | 0.42 |
| Macro F1 | 0.71 |
| Executed-movement runs | 71.2% |
| Imagined-movement runs | 70.7% |
| Mean ± SD across subjects | 71.0% ± 13.1% (range 48.9–95.6%) |
| Subjects significantly above chance (binomial, p < 0.05) | 11 / 14 |
| Validation accuracy, 15 validation subjects (best epoch 67 of 97) | 77.6% |

<p align="center">
  <img src="results/figures/per_subject_accuracy.png" width="760" alt="Per-subject test accuracy">
</p>

<p align="center">
  <img src="results/figures/confusion_matrix.png" width="360" alt="Confusion matrix">
  <img src="results/figures/training_curves.png" width="620" alt="Training curves">
</p>

## 5. Discussion

**Cross-subject decoding works, but not for everyone.** A model that never saw the
14 test subjects classifies their single trials at 71.0%, well above chance
(p ≈ 10⁻⁵⁰). It is also close to the 77.6% reached on the validation subjects, so
the result is not an artefact of one lucky subject group. Errors are roughly
symmetric, with a slight bias toward predicting "right" (73.8% recall for right vs
68.1% for left).

**Inter-subject variability dominates.** Per-subject accuracy ranges from 49% to 96%
(SD 13 points). Eleven of 14 subjects are significantly above chance. S099 and S109
are at chance level and S098 is just below the significance threshold. This matches
the well-known "BCI inefficiency" phenomenon: for some people the population-level
spatial patterns learned from other subjects do not transfer. The pooled number
hides this, which is why the per-subject view matters for a real BCI.

**Imagery is as decodable as execution.** Imagined-movement runs (70.7%) and
executed-movement runs (71.2%) are practically indistinguishable, at the population
level and within most subjects (see `results/per_subject.csv`). This is consistent
with motor imagery and execution sharing the same contralateral mu/beta
desynchronisation, and supports training on both run types together.

**No overfitting, but a capacity ceiling.** Training accuracy (74.5% at the best
epoch) stays below validation accuracy throughout, because dropout is active during
training. Both curves plateau after ~70 epochs. The limit is therefore not
memorisation of the training subjects. More likely it is the mismatch between
subjects, which points to subject adaptation rather than a bigger model as the next
step.

**Resampling instead of dropping.** S100, recorded at 128 Hz and previously excluded,
is decoded at 67% after resampling to 160 Hz, so including these subjects costs
nothing.

**Context.** Published numbers on this dataset are often not comparable because the
evaluation protocols differ. For example, Roots et al. (2020) report 68% for EEGNet and
84% for their EEGNet-Fusion on left/right imagery, but they pool trials from all
subjects into a random 70/10/20 split, so the same people appear in training and test.
The subject-held-out protocol used here is stricter and closer to the real
"new user, no calibration" use case.

## 6. Limitations

- **One split, one seed.** The confidence interval covers trial-level sampling noise,
  but not the variation from a different subject split or random initialisation.
- **Small test population.** 14 subjects. Per-subject numbers are noisy (~90 trials each).
- **No classical baseline yet.** A CSP + LDA model on the same split would show how
  much the CNN adds.
- **Trial independence.** The pooled binomial test treats trials as independent,
  although trials from one subject are correlated. The per-subject analysis is the
  more conservative view.
- **Scaling choice.** The scaler standardises each (channel, time-sample) position
  separately. Per-channel or per-trial normalisation is more common in EEG work and
  may transfer better across subjects.
- **Offline only.** 4-second windows after a known cue, not continuous online decoding.

## 7. Future work

- **Classical baseline:** CSP + LDA (and Riemannian tangent-space + logistic regression)
  on the identical split.
- **Robust evaluation:** leave-one-subject-out or k-fold over subjects, several seeds,
  mean ± SD.
- **Subject adaptation:** fine-tune on a few calibration trials per new user, or apply
  Euclidean alignment, to lift the subjects near chance level.
- **Interpretability:** plot EEGNet's learned spatial filters as scalp topographies.
  Physiologically plausible filters should focus on C3/C4 over the motor cortex.
- **Towards online BCI:** shorter sliding windows and latency measurements.
- **Data augmentation:** noise injection, time shifts, channel dropout.

## 8. Reproduce

```bash
git clone https://github.com/RayValery/EEG-Motor-Imagery-Classification.git
cd EEG-Motor-Imagery-Classification
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python download_physionet.py            # ~1.6 GB into data/ (skips existing files)
python -m src.main --mode test          # evaluate the saved model (~1 min)
python -m src.main --mode train         # retrain from scratch, then evaluate
```

Both modes write `results/metrics.json`, `results/per_subject.csv`,
`results/test_predictions.csv` and the figures in `results/figures/`. All settings
(subject split, filter band, epoch window, EEGNet and training hyper-parameters, and
`TASK = "both" | "execution" | "imagery"`) are in [`src/config.py`](src/config.py).
To keep the data elsewhere, set `EEG_DATA_DIR`.

```
├── download_physionet.py     # data download
├── src/
│   ├── config.py             # all parameters
│   ├── preprocessing.py      # load EDF, resample, band-pass, epoch
│   ├── data_preparation.py   # standardisation, reshaping
│   ├── models.py             # EEGNet
│   ├── train.py              # training loop, callbacks
│   ├── evaluate.py           # metrics, per-subject analysis, result files
│   ├── visualize.py          # figures
│   └── main.py               # CLI entry point
├── models/                   # trained model, scaler, training history
└── results/                  # metrics, per-subject table, predictions, figures
```

## References

- Lawhern, V. J. et al. (2018). EEGNet: a compact convolutional neural network for
  EEG-based brain–computer interfaces. *Journal of Neural Engineering*, 15(5).
  [arXiv:1611.08024](https://arxiv.org/abs/1611.08024)
- Schalk, G. et al. (2004). BCI2000: a general-purpose brain-computer interface (BCI)
  system. *IEEE Transactions on Biomedical Engineering*, 51(6), 1034–1043.
- Goldberger, A. L. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet.
  *Circulation*, 101(23), e215–e220.
- Roots, K., Muhammad, Y., & Muhammad, N. (2020). Fusion convolutional neural network
  for cross-subject EEG motor imagery classification. *Computers*, 9(3), 72.

## License

MIT, see [LICENSE](LICENSE). The dataset is distributed by PhysioNet under the
Open Data Commons Attribution License v1.0.
