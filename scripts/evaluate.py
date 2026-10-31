"""Evaluate the saved model on the 14 held-out test subjects (about 1 minute).

    python scripts/evaluate.py

Writes results/metrics.json, results/per_subject.csv, results/test_predictions.csv
and the figures in figures/.
"""
from eeg_mi.pipeline import evaluate

if __name__ == "__main__":
    evaluate()
