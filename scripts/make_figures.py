"""Redraw the README figures from results/ and models/training_history.json.

    python scripts/make_figures.py

Does not need the EEG data or TensorFlow.
"""
from eeg_mi.pipeline import make_figures

if __name__ == "__main__":
    make_figures()
