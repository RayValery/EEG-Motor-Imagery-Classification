"""Download the left/right-fist runs of the PhysioNet EEG Motor Movement/Imagery Dataset.

    python scripts/download_data.py

Fetches runs 3, 7, 11 (executed movement) and 4, 8, 12 (imagined movement) for all
109 subjects (~1.6 GB) into the folder the pipeline expects (see src/eeg_mi/config.py).
Files that already exist are skipped, so the script can be re-run after an interruption.
"""
from pathlib import Path

import requests
from tqdm import tqdm

BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0"
LOCAL_DIR = (Path(__file__).resolve().parents[1] / "data" / "Physio-Net" / "MNE-eegbci-data"
             / "files" / "eegmmidb" / "1.0.0")
SUBJECTS = [f"S{i:03d}" for i in range(1, 110)]
RUNS = [3, 4, 7, 8, 11, 12]


def download_file(url, local_path):
    if local_path.exists():
        return
    tmp_path = local_path.with_suffix(local_path.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            with open(tmp_path, "wb") as f, tqdm(desc=local_path.name, total=total,
                                                 unit="B", unit_scale=True, leave=False) as bar:
                for chunk in response.iter_content(1 << 16):
                    f.write(chunk)
                    bar.update(len(chunk))
        tmp_path.rename(local_path)
    except Exception as e:  # keep going; a re-run picks up what failed
        tmp_path.unlink(missing_ok=True)
        print(f"Failed to download {url}: {e}")


def main():
    for subj in tqdm(SUBJECTS, desc="subjects"):
        subj_dir = LOCAL_DIR / subj
        subj_dir.mkdir(parents=True, exist_ok=True)
        for run in RUNS:
            filename = f"{subj}R{run:02d}.edf"
            download_file(f"{BASE_URL}/{subj}/{filename}", subj_dir / filename)
    print(f"Done. Data in {LOCAL_DIR}")


if __name__ == "__main__":
    main()
