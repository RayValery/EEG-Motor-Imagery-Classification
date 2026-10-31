"""Evaluation on held-out subjects: pooled metrics, per-subject metrics, result files."""
import csv
import json

import numpy as np
from scipy.stats import binom, binomtest
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score)

from .config import config
from .data_preparation import transform
from .preprocessing import load_subjects


def chance_threshold(n_trials, alpha=0.05):
    """Smallest accuracy that beats 50% chance at level ``alpha`` (one-sided binomial)."""
    k = binom.ppf(1 - alpha, n_trials, 0.5) + 1
    return float(k / n_trials)


def predict_subjects(model, scaler, subject_ids):
    """Load, scale and classify every trial of the given subjects."""
    X, y, run_type, subject = load_subjects(subject_ids)
    proba = model.predict(transform(X, scaler), batch_size=config.BATCH_SIZE, verbose=0)
    return {"y_true": y, "y_pred": proba.argmax(axis=1), "p_right": proba[:, 1],
            "run_type": run_type, "subject": subject}


def compute_metrics(pred, history=None):
    """Pooled and per-subject metrics. Returns (metrics dict, per-subject rows)."""
    y, p, kind, subj = pred["y_true"], pred["y_pred"], pred["run_type"], pred["subject"]
    n_correct = int((y == p).sum())
    ci = binomtest(n_correct, len(y), 0.5).proportion_ci(confidence_level=0.95)

    rows = []
    for s in np.unique(subj):
        m = subj == s
        acc = accuracy_score(y[m], p[m])
        rows.append({
            "subject": f"S{s:03d}",
            "n_trials": int(m.sum()),
            "accuracy": round(acc, 4),
            "accuracy_execution": round(accuracy_score(y[m & (kind == "execution")],
                                                       p[m & (kind == "execution")]), 4),
            "accuracy_imagery": round(accuracy_score(y[m & (kind == "imagery")],
                                                     p[m & (kind == "imagery")]), 4),
            "chance_threshold_p05": round(chance_threshold(int(m.sum())), 4),
            "above_chance": bool(acc >= chance_threshold(int(m.sum()))),
        })
    subj_acc = np.array([r["accuracy"] for r in rows])

    metrics = {
        "test_subjects": [r["subject"] for r in rows],
        "n_subjects": len(rows),
        "n_trials": int(len(y)),
        "accuracy": round(accuracy_score(y, p), 4),
        "accuracy_95ci": [round(ci.low, 4), round(ci.high, 4)],
        "cohen_kappa": round(cohen_kappa_score(y, p), 4),
        "macro_f1": round(f1_score(y, p, average="macro"), 4),
        "binomial_p_vs_chance": float(binomtest(n_correct, len(y), 0.5,
                                                alternative="greater").pvalue),
        "accuracy_execution_runs": round(accuracy_score(y[kind == "execution"],
                                                        p[kind == "execution"]), 4),
        "accuracy_imagery_runs": round(accuracy_score(y[kind == "imagery"],
                                                      p[kind == "imagery"]), 4),
        "per_subject_accuracy_mean": round(float(subj_acc.mean()), 4),
        "per_subject_accuracy_std": round(float(subj_acc.std(ddof=1)), 4),
        "per_subject_accuracy_min": float(subj_acc.min()),
        "per_subject_accuracy_max": float(subj_acc.max()),
        "subjects_above_chance": int(sum(r["above_chance"] for r in rows)),
        "confusion_matrix": confusion_matrix(y, p).tolist(),
        "confusion_matrix_labels": list(config.CLASS_NAMES),
    }
    if history:
        best = int(np.argmax(history["val_accuracy"]))
        metrics["best_epoch"] = best + 1
        metrics["epochs_trained"] = len(history["val_accuracy"])
        metrics["validation_accuracy_best_epoch"] = round(history["val_accuracy"][best], 4)
        metrics["train_accuracy_best_epoch"] = round(history["accuracy"][best], 4)
    return metrics, rows


def save_results(metrics, rows, pred):
    """Write metrics.json, per_subject.csv and test_predictions.csv to results/."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(config.RESULTS_DIR / "per_subject.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(config.RESULTS_DIR / "test_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "run_type", "y_true", "y_pred", "p_right"])
        for i in range(len(pred["y_true"])):
            w.writerow([f"S{pred['subject'][i]:03d}", pred["run_type"][i],
                        int(pred["y_true"][i]), int(pred["y_pred"][i]),
                        round(float(pred["p_right"][i]), 4)])


def print_summary(metrics):
    m = metrics
    print("\n" + "=" * 60)
    print(f"Test set: {m['n_subjects']} unseen subjects, {m['n_trials']} trials")
    print(f"Accuracy      {m['accuracy']:.1%}  (95% CI {m['accuracy_95ci'][0]:.1%}-"
          f"{m['accuracy_95ci'][1]:.1%}, p = {m['binomial_p_vs_chance']:.1e} vs 50%)")
    print(f"Cohen's kappa {m['cohen_kappa']:.3f}   macro-F1 {m['macro_f1']:.3f}")
    print(f"Executed runs {m['accuracy_execution_runs']:.1%}   "
          f"imagined runs {m['accuracy_imagery_runs']:.1%}")
    print(f"Per subject   {m['per_subject_accuracy_mean']:.1%} +/- "
          f"{m['per_subject_accuracy_std']:.1%} (range {m['per_subject_accuracy_min']:.1%}-"
          f"{m['per_subject_accuracy_max']:.1%}); {m['subjects_above_chance']}/"
          f"{m['n_subjects']} subjects above chance")
    print("=" * 60)
