# Synchronization

## How the release is synchronized

EgoBrain-Mini is synchronized through an **EEG-anchored, cross-modal calibration**: the EEG is the
reference clock, and the timeline of every other modality was corrected to match it, rather than
aligning the modalities pairwise. A sub-action runs from the on-screen task prompt to the
participant's end click, both logged by the EEG system as interval markers, so every segment's
boundaries come from the EEG's own log.

The alignment was fitted per subject and then checked frame by frame at independent anchors: the
on-screen task banner switching against the EEG marker, and desk-clock ticks where a clock is
legible. Every released subject was reviewed by hand, on all of its sub-actions.

## What that means for the files

Every file of a segment covers the same interval `[start_ts, end_ts]` (Unix seconds on the EEG
clock, in `meta.json`). Time `t`, in seconds from the segment start, is therefore the same instant
in every file, and turns into each file's own index like this:

| File | Index for time `t` |
|---|---|
| `eeg/clean.npy` | sample `floor(t × 200)` |
| `eeg/raw.npy` | sample `floor(t × 256)` |
| `audio/ego.wav` | sample `floor(t × 16000)` |
| `video/ego.mp4` | frame `floor(t × 30000 / 1001)` |
| `imu/imu.parquet` | rows with `t0 ≤ ts − start_ts < t1`; the IMU has timestamps, and its rate varies |

`egobrain_mini.align` does these conversions. `index_range()` gives every window of the same
length the same number of samples, wherever it starts. `Aligner` loads a segment once and cuts
windows from it:

```python
from egobrain_mini import Aligner, MiniDataset, sliding_windows

seg = MiniDataset("EgoBrain-Mini").segment("P0001_phase2_022_drink-water-b")
al = Aligner(seg, eeg="clean", imu=True, audio=True)
for t0, t1 in sliding_windows(seg.duration, length=2.0, step=1.0):
    w = al.window(t0, t1)
    w["eeg"]           # [32, 400]
    w["imu"]           # IMU rows in [t0, t1), all four sensors
    w["audio"]         # [32000]
    w["video_frames"]  # range of ego.mp4 frame indices (not decoded)
    w["complete"]      # False if the window runs past the end of any array
```

Points to know:

- **The IMU rate is not fixed.** P0002–P0021 logged at about 10 Hz, the other subjects at about
  200 Hz, and in six subjects one of the four sensors logged slower than the other three. Use the
  timestamps, or `seg.imu_rate(device)`; do not assume a sample grid.
- **At about 200 Hz, IMU timestamps come in batches.** The logger stamps every sample of a
  Bluetooth batch with the batch's arrival time, so consecutive rows often share a `ts`.
  `seg.imu(respaced=True)` spreads each batch evenly up to the next one, which makes `ts` strictly
  increasing per sensor.
- **Rows with `is_padded = True`** were filled in at the segment edges so that every sensor spans
  the whole segment; they were not recorded. `seg.imu(drop_padded=True)` leaves them out.
  `meta.json`'s `imu_padding` gives how much was filled in, per sensor and edge.
- **`audio/ego.wav` is cut on video-frame boundaries**, so its length can differ from
  `duration_sec` by a few tens of milliseconds. A window that reaches the very end of a segment can
  get a few audio samples less; `Aligner.window()` then returns `complete=False`.

## Check it yourself

[`tools/verify_alignment.py`](../tools/verify_alignment.py) is the alignment check that ships in
every subject folder of the release (the same file). It depends only on the downloaded files,
numpy, pandas with pyarrow, and ffmpeg on the PATH. It runs two checks:

1. **Durations.** Every modality of a segment must cover the same length, within `--tol` seconds.
2. **Motion.** It finds the same physical movements in each stream and compares when they happen:
   frame-to-frame change in the lower part of the first-person video (where the hands are), the
   IMU's angular speed, and movement artifacts in the raw EEG (1–15 Hz). Each stream's motion curve
   is slid against the video's; the best match gives the segment's lag. The verdict uses the
   subject's median lag and passes when it is within `--motion-tol` (default 0.2 s).

```bash
python tools/verify_alignment.py EgoBrain-Mini/P0001                    # needs the videos
python tools/verify_alignment.py EgoBrain-Mini/P0001 --durations-only   # no video decoding
```

Run on all 40 subjects of the released files, every subject passes on every stream:

| Stream vs. first-person video | Subjects passing | Median across subjects | Largest subject median |
|---|---|---|---|
| EEG | 40 / 40 | −0.00 s | 0.19 s |
| IMU, four sensors together | 40 / 40 | −0.02 s | 0.05 s |
| `imu_1` left wrist | 40 / 40 | −0.02 s | 0.06 s |
| `imu_2` left upper arm | 40 / 40 | −0.00 s | 0.06 s |
| `imu_3` right wrist | 40 / 40 | −0.04 s | 0.07 s |
| `imu_4` right upper arm | 40 / 40 | −0.02 s | 0.14 s |

The motion check uses sub-actions longer than 45 s (1,260 of the 1,562); shorter ones rarely hold
enough movement for a confident match.

`tests/selfcheck.py` checks a local copy against what the toolkit assumes (array lengths against
`duration_sec`, IMU timestamps inside their segment, windows that fit the arrays), reading only
file headers; see the README.
