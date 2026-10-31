# Cross-subject EEG classification of left- vs right-hand movement and motor imagery

Can a model decode whether someone is moving, or only imagining moving, their left or right hand
from EEG, **in people it has never seen?** This project trains a compact convolutional network
(EEGNet) on 80 subjects of the PhysioNet EEG Motor Movement/Imagery dataset and evaluates it on
14 completely held-out subjects, with no calibration data from the test subjects.

**Outcome**

- **Cross-subject decoding works.** On 14 unseen subjects (1,233 trials), EEGNet classifies single trials at **71.0%** accuracy (95% CI 68.3–73.5%, Cohen's κ = 0.42; chance = 50%) with only 2,850 parameters.
- **Imagined movement is as decodable as executed movement.** 70.7% vs 71.2%, no difference within subjects (paired Wilcoxon p = 0.75), and subjects who are easy to decode in one condition are easy in the other (r = 0.91).
- **Performance is very uneven across people.** Per-subject accuracy ranges from 49% to 96%. 11 of 14 subjects are significantly above chance, 2 are at chance level.
- **The limit is the gap between subjects, not overfitting.** Training accuracy stays at or below validation accuracy, which points to subject adaptation, not a larger model, as the next step.

![Per-subject accuracy](figures/per_subject_accuracy.png)

---

## Contents

- [Research question](#research-question)
- [Data](#data)
- [Approach](#approach)
- [Results](#results)
- [Comparison with published work](#comparison-with-published-work)
- [Limitations](#limitations)
- [Future work](#future-work)
- [Reproducing the results](#reproducing-the-results)
- [Repository structure](#repository-structure)
- [References](#references)

## Research question

Motor-imagery brain–computer interfaces (BCIs) normally need a calibration session for every new
user, because EEG patterns differ a lot between people. A model that works out of the box on new
users would remove that step. Three questions:

1. What accuracy does EEGNet reach on **subjects that were never seen in training**?
2. Is **imagined** movement harder to decode than **executed** movement?
3. How much does performance **vary between individual users**?

## Data

[PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/)
(Schalk et al., 2004; Goldberger et al., 2000), see [`data/`](data/README.md):

| | |
|---|---|
| Subjects | 109 |
| Recording | 64 EEG channels, 160 Hz (3 subjects at 128 Hz) |
| Runs used | 3, 7, 11: open/close the left or right fist. 4, 8, 12: imagine it |
| Cues | T1 = left fist, T2 = right fist, ~15 per run, ~90 trials per subject |
| Classes | left hand (0) vs right hand (1), balanced (50.2% left) |

Executed and imagined runs are pooled for training. Results are reported for each separately.

## Approach

```mermaid
flowchart LR
    A[EDF recordings<br/>runs 3,4,7,8,11,12] --> B[Resample to 160 Hz<br/>S088, S092, S100 are 128 Hz]
    B --> C[Band-pass 8–30 Hz<br/>zero-phase FIR, mu + beta]
    C --> D[Epoch 0–4 s after cue<br/>64 ch × 641 samples]
    D --> E[Standardise<br/>scaler fit on train subjects only]
    E --> F[EEGNet<br/>2,850 parameters]
    F --> G[Left / right]
```

**Subject-wise split.** No subject's data appears in more than one set, so the test score
measures generalisation to new people rather than to new trials of known people.

| Set | Subjects | Trials | Used for |
|---|---|---|---|
| Train | S001–S080 (80) | 7,157 | fitting the scaler and the network |
| Validation | S081–S095 (15) | 1,405 | early stopping, checkpoint selection |
| Test | S096–S109 (14) | 1,233 | scored once, at the end |

**Preprocessing** ([`preprocessing.py`](src/eeg_mi/preprocessing.py)). Each run is band-pass
filtered to 8–30 Hz, which covers the sensorimotor mu and beta rhythms. Their desynchronisation
over the contralateral motor cortex is the classical marker of hand movement and imagery. Epochs
cover 0–4 s after the cue. The three subjects recorded at 128 Hz are resampled to 160 Hz instead
of being dropped. A `StandardScaler` is fitted on the training subjects only and applied unchanged
to validation and test.

**Model** ([`models.py`](src/eeg_mi/models.py)). EEGNet (Lawhern et al., 2018): F1 = 8 temporal
filters (kernel 64 samples = 0.4 s), D = 2 spatial filters per temporal filter, F2 = 16 separable
filters, dropout 0.5 and max-norm constraints. The temporal → depthwise-spatial structure mirrors
the classical filter-bank + CSP pipeline in a single end-to-end network.

**Training** ([`train.py`](src/eeg_mi/train.py)). Adam (lr 1e-3, halved after 15 epochs without
validation-loss improvement), batch size 16, up to 200 epochs, early stopping on validation
accuracy (patience 30), keeping the best validation checkpoint. Seed 42.

**Evaluation protocol** ([`evaluation.py`](src/eeg_mi/evaluation.py)).

1. **Primary metric: trial accuracy** pooled over all test subjects, with a Clopper–Pearson 95% CI and a binomial test against 50%. Classes are balanced, so accuracy and macro F1 agree. Cohen's κ is reported for comparability with BCI literature.
2. **Per-subject accuracy**, each compared to its own binomial chance threshold (p < 0.05, about 60% for 90 trials). This is the view that matters for a real BCI user.
3. **Executed vs imagined runs**, pooled and paired within subjects.

Guards against leakage are covered by tests ([`tests/`](tests/)): train, validation and test
subjects are disjoint and cover all 109 subjects, the scaler only uses training statistics,
T1/T2 map to left/right, and the 128 Hz subjects are resampled rather than dropped.

## Results

All numbers come from [`results/metrics.json`](results/metrics.json) and
[`results/per_subject.csv`](results/per_subject.csv), produced by `python scripts/evaluate.py`.

### 1. Overall accuracy on unseen subjects

| Metric (14 test subjects, 1,233 trials) | Value |
|---|---|
| Accuracy | **71.0%** [68.3%, 73.5%] |
| Cohen's κ | 0.42 |
| Macro F1 | 0.71 |
| Binomial test vs 50% | p ≈ 10⁻⁵⁰ |
| Executed-movement runs | 71.2% |
| Imagined-movement runs | 70.7% |
| Mean ± SD across subjects | 71.0% ± 13.1% (range 48.9–95.6%) |
| Subjects significantly above chance | 11 / 14 |
| Validation accuracy (15 subjects, best epoch 67 of 97) | 77.6% |

<p align="center">
  <img src="figures/confusion_matrix.png" width="360" alt="Confusion matrix">
</p>

- **Well above chance and consistent with validation.** Test accuracy (71.0%) is close to the 77.6% reached on a different group of 15 subjects, so the result is not tied to one subject group. The gap between the two is within the subject-to-subject spread (SD 13 points).
- **Errors are roughly symmetric.** There is a slight bias toward predicting "right" (73.8% recall for right vs 68.1% for left).

### 2. Inter-subject variability

The figure at the top of this page shows accuracy per test subject.

- **Variability dominates.** Accuracy ranges from 49% to 96%. S105 is decoded almost perfectly, while S099 and S109 are at chance and S098 is just below the significance threshold.
- **This is the "BCI inefficiency" phenomenon.** For a minority of people, the population-level spatial patterns learned from other subjects do not transfer. The pooled number hides this, which is why the per-subject view is reported alongside it.
- **Resampling instead of dropping pays off.** S100, recorded at 128 Hz and excluded by many pipelines, is decoded at 67%.

### 3. Executed vs imagined movement

- **No measurable difference.** 71.2% for executed and 70.7% for imagined runs. Within subjects the mean difference is 0.5 points (SD 5.6), executed is better in 7 of 14 subjects, and a paired Wilcoxon test gives p = 0.75.
- **Same subjects, same difficulty.** Per-subject accuracies in the two conditions correlate at r = 0.91.
- **Interpretation.** This is consistent with motor imagery and execution sharing the same contralateral mu/beta desynchronisation, and supports pooling both run types for training.

### 4. Training dynamics

![Training curves](figures/training_curves.png)

- **No overfitting.** Training accuracy (74.5% at the best epoch) stays at or below validation accuracy in 90 of 97 epochs and is never more than 1.5 points above it. Part of this is dropout, which is active only during training. Both curves plateau after ~70 epochs.
- **The ceiling is the subject gap.** Since the model does not memorise the training subjects, more capacity is unlikely to help. Methods that adapt to the new user (alignment, few-shot fine-tuning) are the more promising direction.

## Comparison with published work

Published numbers on this dataset are often not comparable, because evaluation protocols differ.
For example, Roots et al. (2020) report 68% for EEGNet and 84% for their EEGNet-Fusion on
left/right imagery, but they pool trials from all subjects into a random 70/10/20 split, so the
same people appear in training and test. The subject-held-out protocol used here is stricter and
closer to the real "new user, no calibration" use case.

## Limitations

- **One split, one seed.** The confidence interval covers trial-level sampling noise, but not the variation from a different subject split or random initialisation.
- **Small test population.** 14 subjects with ~90 trials each, so per-subject numbers are noisy.
- **No classical baseline yet.** A CSP + LDA model on the same split would show how much the CNN adds.
- **Trial independence.** The pooled binomial test treats trials as independent, although trials from one subject are correlated. The per-subject analysis is the more conservative view.
- **Scaling choice.** The scaler standardises each (channel, time-sample) position separately. Per-channel or per-trial normalisation is more common in EEG work and may transfer better across subjects.
- **Offline only.** 4-second windows after a known cue, not continuous online decoding.

## Future work

1. **Classical baselines.** CSP + LDA and Riemannian tangent-space + logistic regression on the identical split.
2. **Robust evaluation.** Leave-one-subject-out or k-fold over subjects, several seeds, mean ± SD.
3. **Subject adaptation.** Euclidean alignment of each subject's covariance, or fine-tuning on a few calibration trials, to lift the subjects that are at chance level.
4. **Interpretability.** Plot EEGNet's learned spatial filters as scalp topographies. Physiologically plausible filters should focus on C3/C4 over the motor cortex.
5. **Towards online BCI.** Shorter sliding windows and latency measurements.
6. **Data augmentation.** Noise injection, time shifts, channel dropout.

## Reproducing the results

```bash
git clone https://github.com/RayValery/EEG-Motor-Imagery-Classification.git
cd EEG-Motor-Imagery-Classification
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python scripts/download_data.py       # ~1.6 GB into data/ (skips existing files)
pytest                                # split, leakage and preprocessing checks (~1 min)

python scripts/evaluate.py            # evaluate the saved model -> results/, figures/ (~1 min)
python scripts/train.py               # retrain from scratch, then evaluate (~1-2 h on CPU)
python scripts/make_figures.py        # redraw figures from results/ only
```

All settings (subject split, filter band, epoch window, EEGNet and training hyper-parameters, and
`TASK = "both" | "execution" | "imagery"`) are in [`config.py`](src/eeg_mi/config.py). All
randomness is seeded (`RANDOM_SEED = 42`). Results were produced with the exact versions in
`requirements.txt` (Python 3.11). To keep the data elsewhere, set `EEG_DATA_DIR`.

## Repository structure

```
data/                     EEG recordings, downloaded (see data/README.md)
src/eeg_mi/
  config.py               paths, subject split, signal and training parameters
  preprocessing.py        EDF loading, resampling, band-pass filtering, epoching
  data_preparation.py     standardisation fitted on training subjects, reshaping
  models.py               EEGNet
  train.py                training loop, callbacks
  evaluation.py           pooled and per-subject metrics, result files
  visualize.py            README figures
  pipeline.py             train / evaluate / make_figures steps used by the scripts
scripts/
  download_data.py        fetch the six runs used, for all 109 subjects
  train.py                train from scratch, then evaluate
  evaluate.py             evaluate the saved model
  make_figures.py         redraw figures from saved results
models/                   trained model, scaler, training history
results/                  metrics, per-subject table, per-trial predictions
figures/                  PNG figures used in this README
tests/                    pytest suite
```

## References

- Lawhern, V. J. et al. (2018). EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering*, 15(5), 056013. [arXiv:1611.08024](https://arxiv.org/abs/1611.08024)
- Schalk, G. et al. (2004). BCI2000: a general-purpose brain-computer interface (BCI) system. *IEEE Transactions on Biomedical Engineering*, 51(6), 1034–1043.
- Goldberger, A. L. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215–e220.
- Roots, K., Muhammad, Y., & Muhammad, N. (2020). Fusion convolutional neural network for cross-subject EEG motor imagery classification. *Computers*, 9(3), 72.

## License

MIT, see [LICENSE](LICENSE). The dataset is distributed by PhysioNet under the Open Data Commons
Attribution License v1.0.

---

**Author:** Valerie Salivon
