import os
import requests
from pathlib import Path
from tqdm import tqdm

# --- Config ---
BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0"
LOCAL_DIR = Path("data/Physio-Net/MNE-eegbci-data/files/eegmmidb/1.0.0")

# Ensure local directory exists
LOCAL_DIR.mkdir(parents=True, exist_ok=True)

# Subjects 1–109 (S001, S002, ...)
SUBJECTS = [f"S{str(i).zfill(3)}" for i in range(1, 110)]
RUNS = [3, 4, 7, 8, 11, 12]  # only motor imagery runs we need

def download_file(url, local_path):
    """Download a single file with progress bar if not already downloaded."""
    if local_path.exists():
        print(f"✅ Already exists: {local_path.name}")
        return

    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))
        with open(local_path, "wb") as f, tqdm(
            desc=local_path.name, total=total_size, unit="B", unit_scale=True
        ) as pbar:
            for chunk in response.iter_content(1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        print(f"💾 Saved: {local_path}")
    except Exception as e:
        print(f"❌ Failed to download {url}: {e}")

def main():
    for subj in SUBJECTS:
        subj_dir = LOCAL_DIR / subj
        subj_dir.mkdir(exist_ok=True)

        for run in RUNS:
            run_str = f"R{str(run).zfill(2)}"
            for ext in ["edf", "edf.event"]:
                filename = f"{subj}{run_str}.{ext}"
                url = f"{BASE_URL}/{subj}/{filename}"
                local_path = subj_dir / filename
                download_file(url, local_path)

if __name__ == "__main__":
    main()
