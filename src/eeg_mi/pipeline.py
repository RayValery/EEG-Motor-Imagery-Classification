"""End-to-end steps used by the scripts in scripts/.

train()     preprocess the training and validation subjects, fit the scaler, train EEGNet
evaluate()  score the saved model on the held-out test subjects, write results/ and figures/
"""
import csv
import json

from .utils import set_random_seeds  # noqa: I001  (sets TF log level before TF import)

import joblib

from .config import config
from .data_preparation import fit_scaler, transform
from .evaluation import compute_metrics, predict_subjects, print_summary, save_results
from .preprocessing import load_subjects
from .visualize import make_all_figures

__all__ = ["train", "evaluate", "make_figures", "set_random_seeds"]


def train():
    from .train import train_model

    set_random_seeds(config.RANDOM_SEED)
    print("Loading training subjects ...")
    X_train, y_train, _, _ = load_subjects(config.TRAIN_SUBJECTS)
    print("Loading validation subjects ...")
    X_val, y_val, _, _ = load_subjects(config.VALID_SUBJECTS)

    scaler = fit_scaler(X_train)  # fitted on training subjects only
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, config.SCALER_PATH)

    X_train, X_val = transform(X_train, scaler), transform(X_val, scaler)
    train_model(X_train, y_train, X_val, y_val)


def _load_history():
    if config.HISTORY_PATH.exists():
        return json.loads(config.HISTORY_PATH.read_text())
    return None


def evaluate():
    from tensorflow.keras import models

    model = models.load_model(config.BEST_MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)
    history = _load_history()

    print("Loading test subjects ...")
    pred = predict_subjects(model, scaler, config.TEST_SUBJECTS)
    metrics, rows = compute_metrics(pred, history)
    save_results(metrics, rows, pred)
    make_all_figures(metrics, rows, history)
    print_summary(metrics)


def make_figures():
    """Redraw the figures from the saved result files, without loading EEG data."""
    metrics = json.loads((config.RESULTS_DIR / "metrics.json").read_text())
    with open(config.RESULTS_DIR / "per_subject.csv", newline="") as f:
        rows = [{**r, "accuracy": float(r["accuracy"]),
                 "chance_threshold_p05": float(r["chance_threshold_p05"]),
                 "above_chance": r["above_chance"] == "True"}
                for r in csv.DictReader(f)]
    make_all_figures(metrics, rows, _load_history())
