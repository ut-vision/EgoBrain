# Known data issues and quality flags

The released files are left as recorded; known problems are documented next to the data instead.
`egobrain_mini.quality` reads that documentation and tells you, for any time window, what it
touches. Nothing in the toolkit changes data.

## The issues

| Issue | Where it is recorded | Extent in the release |
|---|---|---|
| **EEG signal quality** — an electrode came loose (`signal_quality_poor`), or an ear reference electrode lost contact (`reference_contact_lost`) | `meta.json` → `eeg_quality_flags`: `rel_start`, `rel_end` (seconds from the segment start), `issue` | 47 segments: P0008 (15 of 39) and P0020 (32 of 39) |
| **Repeated tail of `clean.npy`** — the last samples repeat the final value | `meta.json` → `clean_pad_back_sec` | the 40 closing-calibration segments, 0.4–1.8 s each; `raw.npy` is not affected |
| **IMU at about 10 Hz** | `meta.json` → `imu_hz`, `imu_hz_per_device` | P0002–P0021 (early sessions); the other subjects log at about 200 Hz |
| **One slow IMU sensor** — Bluetooth packet loss on one unit | `meta.json` → `imu_hz_per_device` | six subjects: P0025 `imu_3` ~58 Hz, P0029 `imu_2` ~63 Hz, P0031 `imu_1` ~61 Hz, P0035 `imu_4` ~159 Hz, P0037 `imu_1` ~49 Hz, P0039 `imu_2` ~152 Hz |
| **A stretch with no IMU data** | found from `imu.parquet` by `quality.imu_gaps()` | one in the release: `P0015_phase2_036_play-puzzle`, 529.1–782.2 s, all four sensors (253 s) |
| **IMU rows filled in at the segment edges** | `imu.parquet` → `is_padded`; `meta.json` → `imu_padding` | at most 0.25 s per sensor and edge |
| **Not task data** — the participant was off task or interrupted | `video/redaction_windows.json`, reason starting with "not task" | 8 windows |
| **Interaction** — another person was involved | `video/redaction_windows.json`, reason starting with "interaction" | 14 windows |
| **Privacy redaction** — part of the picture blurred, or audio muted | `video/redaction_windows.json`, `blur_video` / `mute_audio` | 113 segments; 6 more have a "not task" or "interaction" span blacked out, blurred or muted |

In the EEG rows, video, audio and IMU are unaffected; in the IMU rows, video, audio and EEG are
unaffected. The dataset card describes these issues in more detail.

## Per window

```python
from egobrain_mini import MiniDataset, quality, sliding_windows

seg = MiniDataset("EgoBrain-Mini").segment("P0020_phase2_008_draw-tracing")
gaps = quality.imu_gaps(seg)                      # reads imu.parquet; [] for almost every segment
for t0, t1 in sliding_windows(seg.duration, length=4.0, step=4.0):
    issues = quality.window_issues(seg, t0, t1, imu_gaps=gaps)
    if quality.excluded(issues, uses_eeg=True, uses_imu=True):
        continue                                  # e.g. {'eeg:reference_contact_lost'}
    ...
```

`window_issues(seg, t0, t1)` returns a set of these names:

| Issue | Meaning | Dropped by `DEFAULT_POLICY` |
|---|---|---|
| `eeg:signal_quality_poor`, `eeg:reference_contact_lost` | the window overlaps an `eeg_quality_flags` range | when the model reads EEG |
| `eeg:clean_pad` | the window reaches into the repeated tail of `clean.npy` | when the model reads clean EEG |
| `not_task` | the window overlaps a "not task data" span | always |
| `imu_gap` | the window overlaps a stretch without IMU rows (only checked if you pass `imu_gaps=`) | when the model reads IMU |
| `interaction` | the window overlaps an "interaction" span | no, reported only |
| `video_redacted`, `audio_muted` | the window overlaps a blurred or muted range | no, reported only |
| `calibration` | the segment is a calibration segment | `ds.segments()` leaves these out unless `tasks_only=False` |

`excluded(issues, uses_eeg=..., uses_imu=...)` applies the policy. The policy is a plain
dictionary: pass your own as `policy=` to change it. For example, the dataset card advises
excluding P0020's flagged EEG from band-power and amplitude analyses only, while the default
policy drops it for any EEG use.

Other helpers:

- `quality.slow_imu_devices(seg)` lists the sensors far below the others in that segment.
- `quality.imu_gaps(seg, min_gap=1.0)` returns `(t0, t1, device)` for every stretch of at least
  `min_gap` seconds in which a sensor recorded nothing. With the default of one second it finds
  only the P0015 stretch above in the whole release.
- `quality.eeg_flags(seg)` and `quality.redaction_intervals(seg)` return the raw ranges.

`tests/selfcheck.py` checks that the default policy drops the windows inside every EEG flag of your
copy, with a control that must fail.
