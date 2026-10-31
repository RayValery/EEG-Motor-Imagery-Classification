"""Loading, filtering and epoching of the PhysioNet EEGMMIDB recordings."""
import mne
import numpy as np

from .config import config

mne.set_log_level("ERROR")


def load_subject(subject_id, data_dir=None, runs=None):
    """Load all left/right-fist runs of one subject.

    Each run is resampled to ``config.SAMPLING_RATE`` if needed, band-pass filtered
    (``LOW_CUT``-``HIGH_CUT`` Hz) and cut into epochs of ``T_MIN``-``T_MAX`` s after
    each T1 (left fist) / T2 (right fist) cue.

    Returns:
        X: float32 array (n_trials, n_channels, n_samples)
        y: int array (n_trials,), 0 = left hand, 1 = right hand
        run_type: str array (n_trials,), "execution" or "imagery"
        Returns (None, None, None) if no run could be loaded.
    """
    data_dir = data_dir or config.DATA_DIR
    runs = runs or config.runs()
    X_list, y_list, kind_list = [], [], []

    for run in runs:
        path = data_dir / f"S{subject_id:03d}" / f"S{subject_id:03d}R{run:02d}.edf"
        if not path.exists():
            print(f"  missing file {path.name}")
            continue

        raw = mne.io.read_raw_edf(path, preload=True)
        if raw.info["sfreq"] != config.SAMPLING_RATE:
            raw.resample(config.SAMPLING_RATE)
        raw.filter(config.LOW_CUT, config.HIGH_CUT, fir_design="firwin",
                   skip_by_annotation="edge")

        events, _ = mne.events_from_annotations(raw, event_id={"T1": 1, "T2": 2})
        epochs = mne.Epochs(raw, events, event_id={"left_hand": 1, "right_hand": 2},
                            tmin=config.T_MIN, tmax=config.T_MAX, picks="eeg",
                            baseline=None, preload=True, on_missing="ignore")
        if len(epochs) == 0:
            continue

        X_list.append(epochs.get_data().astype(np.float32))
        y_list.append(epochs.events[:, -1] - 1)
        kind = "execution" if run in config.EXECUTION_RUNS else "imagery"
        kind_list.append(np.full(len(epochs), kind))

    if not X_list:
        return None, None, None
    return np.concatenate(X_list), np.concatenate(y_list), np.concatenate(kind_list)


def load_subjects(subject_ids, data_dir=None):
    """Load and stack several subjects.

    Returns:
        X, y, run_type (as in ``load_subject``) and ``subject`` (int array with the
        subject id of every trial).
    """
    X_all, y_all, kind_all, subj_all = [], [], [], []
    for sid in subject_ids:
        X, y, kind = load_subject(sid, data_dir)
        if X is None:
            print(f"  S{sid:03d}: no usable trials, skipped")
            continue
        X_all.append(X)
        y_all.append(y)
        kind_all.append(kind)
        subj_all.append(np.full(len(y), sid))
    X, y = np.concatenate(X_all), np.concatenate(y_all)
    kind, subj = np.concatenate(kind_all), np.concatenate(subj_all)
    print(f"  loaded {len(np.unique(subj))} subjects, {len(y)} trials "
          f"(left {np.sum(y == 0)}, right {np.sum(y == 1)}), shape {X.shape}")
    return X, y, kind, subj
