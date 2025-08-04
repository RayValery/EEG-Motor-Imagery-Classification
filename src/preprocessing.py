"""
Data Loading and Preprocessing Pipeline
=======================================
This cell defines functions to load, filter, and epoch the PhysioNet EEGMMIDB dataset
using the MNE library. The code is enhanced to handle potential variations in trial lengths.
"""
import os

import mne
import numpy as np

from config import config


def load_and_preprocess_subject_data(subject_id, base_path):
    """
    Loads all motor imagery runs for a single subject, applies a bandpass
    filter, and extracts epochs.

    Returns:
        A tuple of (epochs, labels) or (None, None) if loading fails.
    """
    # Motor imagery runs for Task 1 (left/right fist)
    mi_runs = [3, 4, 7, 8, 11, 12]

    raw_files = []
    for run_id in mi_runs:
        subject_str = f"S{subject_id:03d}"
        run_str = f"R{run_id:02d}"
        file_path = f"{base_path}/{subject_str}/{subject_str}{run_str}.edf"

        if os.path.exists(file_path):
            try:
                raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
                raw_files.append(raw)
            except Exception as e:
                print(f"❌ Error loading {file_path}: {e}")
        else:
            # This is a common occurrence as not all subjects completed all runs.
            pass

    if not raw_files:
        return None, None

    # Concatenate all runs for the subject
    raw_concat = mne.concatenate_raws(raw_files, verbose=False)

    # Apply bandpass filter for mu and beta rhythms
    raw_concat.filter(config.LOW_CUT, config.HIGH_CUT, fir_design='firwin', skip_by_annotation='edge', verbose=False)

    # Extract events from annotations
    events, event_id = mne.events_from_annotations(raw_concat, verbose=False)

    # Define epochs around motor imagery cues (T1: left, T2: right)
    picks = mne.pick_types(raw_concat.info, meg=False, eeg=True, stim=False, eog=False, exclude='bads')

    # Create epochs, dropping the last trial if it's too short
    try:
        epochs = mne.Epochs(raw_concat, events, dict(left_hand=2, right_hand=3),
                            tmin=config.T_MIN, tmax=config.T_MAX, proj=True,
                            picks=picks, baseline=None, preload=True, verbose=False, on_missing='warn')
    except ValueError:
        # This can happen if no valid events are found after filtering
        return None, None

    labels = epochs.events[:, -1] - 2  # Map labels to 0 (left) and 1 (right)

    return epochs.get_data(), labels


def load_dataset_for_subjects(subject_list, base_path):
    """
    Loads and concatenates data for a list of subjects, ensuring all trials
    have a consistent length.

    Returns:
        A tuple of (all_data, all_labels).
    """
    all_epochs_list = []
    all_labels_list = []
    expected_n_samples = None

    for subject_id in subject_list:
        print(f"🔄 Processing Subject {subject_id:03d}...", end=" ")
        epochs, labels = load_and_preprocess_subject_data(subject_id, config.BASE_PATH)

        if epochs is not None and len(epochs) > 0:
            # --- FIX STARTS HERE ---
            # Enforce consistent trial length
            if expected_n_samples is None:
                expected_n_samples = epochs.shape[2]
                print(f"INFO: Setting expected trial length to {expected_n_samples} samples.")

            if epochs.shape[2] != expected_n_samples:
                print(f"⚠️ Mismatched trial length ({epochs.shape[2]}). Skipping subject.")
                continue
            # --- FIX ENDS HERE ---

            all_epochs_list.append(epochs)
            all_labels_list.append(labels)
            print(f"✅ Found {len(epochs)} trials.")
        else:
            print("❌ No valid trials found.")

    if not all_epochs_list:
        return np.array([]), np.array([])

    return np.concatenate(all_epochs_list, axis=0), np.concatenate(all_labels_list, axis=0)