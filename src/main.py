"""Command-line entry point.

    python -m src.main --mode test    # evaluate the saved model on the test subjects
    python -m src.main --mode train   # preprocess, train from scratch, then evaluate

Both modes write results/metrics.json, results/per_subject.csv,
results/test_predictions.csv and the figures in results/figures/.
"""
import argparse
import json

from .utils import set_random_seeds  # noqa: I001  (sets TF log level before TF import)

import joblib
from tensorflow.keras import models

from .config import config
from .data_preparation import fit_scaler, transform
from .evaluate import compute_metrics, predict_subjects, print_summary, save_results
from .preprocessing import load_subjects
from .train import train_model
from .visualize import make_all_figures


def train():
    print("Loading training subjects ...")
    X_train, y_train, _, _ = load_subjects(config.TRAIN_SUBJECTS)
    print("Loading validation subjects ...")
    X_val, y_val, _, _ = load_subjects(config.VALID_SUBJECTS)

    scaler = fit_scaler(X_train)  # fitted on training subjects only
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, config.SCALER_PATH)

    X_train, X_val = transform(X_train, scaler), transform(X_val, scaler)
    train_model(X_train, y_train, X_val, y_val)


def test():
    model = models.load_model(config.BEST_MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)
    history = None
    if config.HISTORY_PATH.exists():
        history = json.loads(config.HISTORY_PATH.read_text())

    print("Loading test subjects ...")
    pred = predict_subjects(model, scaler, config.TEST_SUBJECTS)
    metrics, rows = compute_metrics(pred, history)
    save_results(metrics, rows, pred)
    make_all_figures(metrics, rows, history)
    print_summary(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["train", "test"], default="test")
    args = parser.parse_args()

    set_random_seeds(config.RANDOM_SEED)
    if args.mode == "train":
        train()
    test()


if __name__ == "__main__":
    main()
