# Data

**PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB) v1.0.0**, recorded with the BCI2000
system (Schalk et al., 2004) and distributed by PhysioNet (Goldberger et al., 2000).
The recordings are not stored in this repository. Download them with:

```bash
python scripts/download_data.py   # ~1.6 GB, only the runs used here; re-run to resume
```

Files land in `data/Physio-Net/MNE-eegbci-data/files/eegmmidb/1.0.0/SXXX/SXXXRYY.edf`,
the same layout MNE's `eegbci` loader uses. To keep the data elsewhere, set `EEG_DATA_DIR`.

| | |
|---|---|
| Subjects | 109 (S001–S109) |
| Channels | 64 EEG, 10-10 system |
| Sampling rate | 160 Hz (S088, S092, S100: 128 Hz, resampled to 160 Hz by the pipeline) |
| Format | EDF+, one file per subject and run, cues stored as annotations |

Runs used:

| Runs | Task | Annotations |
|---|---|---|
| 3, 7, 11 | Open and close the left or right fist (executed movement) | T0 rest, **T1 left fist**, **T2 right fist** |
| 4, 8, 12 | Imagine opening and closing the left or right fist | T0 rest, **T1 left fist**, **T2 right fist** |

Each run lasts about 2 minutes and contains ~15 cues of ~4.1 s. The pipeline keeps the T1/T2
cues (label 0 = left, 1 = right) and ignores T0 rest periods. The remaining runs (1–2 baseline,
5/6/9/10/13/14 both fists or both feet) are not downloaded.

Notes:

- Some runs have fewer than 15 usable cues, so subjects contribute 72–90 trials.
- The dataset is distributed under the Open Data Commons Attribution License v1.0.

References

- Schalk, G. et al. (2004). BCI2000: a general-purpose brain-computer interface (BCI) system.
  *IEEE Transactions on Biomedical Engineering*, 51(6), 1034–1043.
- Goldberger, A. L. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*,
  101(23), e215–e220.
- https://physionet.org/content/eegmmidb/1.0.0/
