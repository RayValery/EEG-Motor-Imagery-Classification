"""Train EEGNet from scratch on the training subjects, then evaluate on the test subjects.

    python scripts/train.py

Writes models/ (best checkpoint, scaler, training history), results/ and figures/.
Takes about 1-2 hours on a laptop CPU.
"""
from eeg_mi.pipeline import evaluate, train

if __name__ == "__main__":
    train()
    evaluate()
