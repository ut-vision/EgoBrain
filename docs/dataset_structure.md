# Dataset structure

EgoBrain is published in two forms. This toolkit reads **EgoBrain-Mini**.

| Release | What it holds | Where |
|---|---|---|
| **EgoBrain-Mini** | The everyday-action part of every session (Phase 2), cut into 1,562 sub-actions. Each sub-action has the first-person video, EEG (raw and clean), four IMUs and audio, all on one clock. Privacy-redacted. | [Hugging Face](https://huggingface.co/datasets/ut-vision/EgoBrain-Mini), and a BIDS copy on [NEMAR](https://nemar.org/dataset/nm000629) (DOI [10.82901/nemar.nm000629](https://doi.org/10.82901/nemar.nm000629)) |
| **EgoBrain** (full) | The full-length recordings, not cut into sub-actions: the Phase 2 EEG (EDF), the egocentric 4K video in GoPro chapters, and the IMU logs. | [Hugging Face](https://huggingface.co/datasets/ut-vision/EgoBrain); its dataset card describes its layout |

Both Hugging Face repositories are gated: request access on the dataset page and accept the terms.

## EgoBrain-Mini in numbers

- 40 subjects, P0001–P0040.
- 1,562 sub-actions: 1,482 actions and 80 calibration segments (a `setup-calibration` and a
  `closing-calibration` per subject). Every subject has 39, except P0037, who has 41.
- 63.0 hours: 61.4 hours of actions and 1.6 hours of calibration.
- 29 action classes (`action_class` 0–28) over 10 verbs.
- Sub-actions last from 0.3 s to 17.6 min.

## Layout

```
EgoBrain-Mini/
├── P0001/
│   ├── manifest.json                         index of the subject's segments
│   ├── verify_alignment.py                   the alignment check, see synchronization.md
│   ├── reports/                              offline HTML report (open reports/index.html)
│   └── segments/
│       └── phase2/
│           ├── P0001_phase2_000_setup-calibration/
│           ├── P0001_phase2_001_play-toy/
│           │   ├── meta.json
│           │   ├── eeg/raw.npy
│           │   ├── eeg/clean.npy
│           │   ├── imu/imu.parquet
│           │   ├── audio/ego.wav
│           │   └── video/
│           │       ├── ego.mp4
│           │       ├── ego.json
│           │       └── redaction_windows.json     only in some segments
│           └── ...
├── P0002/
├── ...
└── browse/segments.parquet                   one row per sub-action, for the dataset viewer
```

A segment ID such as `P0001_phase2_022_drink-water-b` is the subject, the phase, the sequence
number and a slug of the action.

## Files in a segment

| File | Content | Shape and rate |
|---|---|---|
| `eeg/raw.npy` | EEG, channel-selected, otherwise unprocessed; float32, µV | `[32, T]` at 256 Hz |
| `eeg/clean.npy` | EEG after detrending, 0.1–75 Hz band-pass, 50 Hz notch, resampling, bad-channel interpolation, average reference and standardization; float32 | `[32, T]` at 200 Hz |
| `imu/imu.parquet` | Four body-worn IMUs in one long table: `device` (`imu_1`…`imu_4`), `ts` (Unix seconds), `is_padded`, and acceleration, angular velocity, angle, magnetic field, quaternion, temperature and battery columns | one row per sample and device; the rate varies, see [quality_flags.md](quality_flags.md) |
| `audio/ego.wav` | The head-mounted camera's microphone; mono PCM16 | 16 kHz |
| `video/ego.mp4` | First-person video, H.264, with its own audio track | 854×480 at 30000/1001 fps |
| `video/ego.json` | The source chapter and frame range the clip was cut from | |
| `video/redaction_windows.json` | Time ranges that were blurred or muted, and "not task data" / "interaction" marks | only where needed |

`T` is the sample count of that one segment, so it differs from segment to segment: for example
a 76.2-s segment has `clean.npy` of shape `[32, 15240]` and `raw.npy` of shape `[32, 19508]`.

IMU sensor placement: `imu_1` left wrist, `imu_2` left upper arm, `imu_3` right wrist,
`imu_4` right upper arm.

## `meta.json`

| Field | Meaning |
|---|---|
| `segment_id`, `subject_id`, `phase`, `sequence` | Identity and order within the session |
| `category` | `task` for an action, `auxiliary` for the two calibration segments |
| `action`, `action_class`, `verb`, `verb_class`, `noun`, `noun_class` | Labels (action segments only) |
| `start_ts`, `end_ts`, `duration_sec` | The segment's interval in Unix seconds on the EEG clock, and its length |
| `modality_presence` | Which modalities the segment has |
| `imu_hz`, `imu_hz_per_device` | Measured IMU rate of the segment, overall and per sensor |
| `imu_padding` | Seconds of IMU rows filled in at each edge, per sensor |
| `eeg_quality_flags` | Present only where the EEG has a known problem; see [quality_flags.md](quality_flags.md) |
| `clean_pad_back_sec` | Closing-calibration segments only: seconds at the end of `clean.npy` that repeat its last value |

`manifest.json` repeats the main fields of every segment of the subject, so the toolkit can build
its index without opening every `meta.json`.

## Loading with the toolkit

```python
from egobrain_mini import MiniDataset

ds = MiniDataset("EgoBrain-Mini")        # works with a partial download
ds.index                                 # one row per segment that is on disk
seg = ds.segment("P0001_phase2_022_drink-water-b")
seg.meta, seg.label, seg.duration
seg.eeg("clean"), seg.eeg("raw")         # memory-mapped arrays
seg.imu(respaced=True)                   # with a column t: seconds from the segment start
seg.audio()                              # (samples, 16000)
seg.read_frames([0, 30, 60])             # needs opencv-python
```
