"""Central configuration for the EEG left- vs right-hand classification pipeline."""
import os
from pathlib import Path


class Config:
    """All experiment parameters in one place."""

    RANDOM_SEED = 42

    # ------------------------------------------------------------------ paths
    BASE_DIR = Path(__file__).resolve().parent.parent
    # Override with the EEG_DATA_DIR environment variable if the data lives elsewhere.
    DATA_DIR = Path(os.environ.get(
        "EEG_DATA_DIR",
        BASE_DIR / "data" / "Physio-Net" / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0",
    ))
    MODEL_DIR = BASE_DIR / "models"
    RESULTS_DIR = BASE_DIR / "results"
    FIGURES_DIR = RESULTS_DIR / "figures"
    BEST_MODEL_PATH = MODEL_DIR / "best_eegnet_model.keras"
    SCALER_PATH = MODEL_DIR / "scaler.pkl"
    HISTORY_PATH = MODEL_DIR / "training_history.json"

    # ---------------------------------------------------------------- dataset
    # PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB): 109 subjects, 64 channels.
    SAMPLING_RATE = 160.0  # Hz. Subjects 88, 92 and 100 were recorded at 128 Hz and are resampled.
    N_CHANNELS = 64
    N_CLASSES = 2
    CLASS_NAMES = ("Left hand", "Right hand")  # annotation T1 -> 0, T2 -> 1

    # Runs that contain left/right fist cues.
    EXECUTION_RUNS = (3, 7, 11)  # the subject actually opens/closes the left or right fist
    IMAGERY_RUNS = (4, 8, 12)    # the subject only imagines the movement
    TASK = "both"                # "both" | "execution" | "imagery"

    # Subject-wise split: no subject appears in more than one set.
    TRAIN_SUBJECTS = list(range(1, 81))   # S001-S080 (80 subjects)
    VALID_SUBJECTS = list(range(81, 96))  # S081-S095 (15 subjects)
    TEST_SUBJECTS = list(range(96, 110))  # S096-S109 (14 subjects)

    # ------------------------------------------------------ signal processing
    LOW_CUT = 8.0    # Hz, lower edge of the mu band
    HIGH_CUT = 30.0  # Hz, upper edge of the beta band
    # Zero-phase FIR band-pass (MNE `firwin` design, default transition bandwidths).
    T_MIN = 0.0      # s, epoch start relative to the cue
    T_MAX = 4.0      # s, epoch end (the cue lasts ~4.1 s) -> 641 samples at 160 Hz

    # ------------------------------------------------------------------ EEGNet
    F1 = 8              # temporal filters
    D = 2               # spatial filters per temporal filter
    F2 = 16             # pointwise filters
    KERNEL_LENGTH = 64  # temporal kernel length (samples), i.e. 0.4 s
    DROPOUT_RATE = 0.5

    # ---------------------------------------------------------------- training
    BATCH_SIZE = 16
    EPOCHS = 200                  # upper bound; early stopping decides
    LEARNING_RATE = 1e-3
    EARLY_STOPPING_PATIENCE = 30  # epochs without val-accuracy improvement
    LR_PATIENCE = 15              # epochs without val-loss improvement before halving the LR

    @classmethod
    def runs(cls):
        """Runs to load for the configured TASK."""
        return {
            "both": tuple(sorted(cls.EXECUTION_RUNS + cls.IMAGERY_RUNS)),
            "execution": cls.EXECUTION_RUNS,
            "imagery": cls.IMAGERY_RUNS,
        }[cls.TASK]

    @classmethod
    def n_samples(cls):
        return int(round((cls.T_MAX - cls.T_MIN) * cls.SAMPLING_RATE)) + 1


config = Config()
