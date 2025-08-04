import mne
from pathlib import Path

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "Physio-Net"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# There are 109 subjects in the EEG Motor Movement/Imagery dataset
SUBJECTS = list(range(1, 110))

# Runs of interest (official PhysioNet description):
#  3,  7, 11 = Task 1 (real left/right fist movements)
#  4,  8, 12 = Task 2 (imagined left/right fist movements)
RUNS = [3, 4, 7, 8, 11, 12]


def download_subject(subject_id: int):
    """Download selected runs for a single subject."""
    print(f"⬇️ Downloading Subject {subject_id:03d}...")
    try:
        paths = mne.datasets.eegbci.load_data(
            subject=subject_id,
            runs=RUNS,
            path=str(DATA_DIR)
        )
        print(f"✅ Downloaded {len(paths)} files for Subject {subject_id:03d}")
        return paths
    except Exception as e:
        print(f"❌ Error for Subject {subject_id:03d}: {e}")
        return []


if __name__ == "__main__":
    for subj in SUBJECTS:
        download_subject(subj)

    print("🎉 Download finished for all subjects!")
