# EgoBrain

**TL;DR:** The world's first egocentric dataset fully synchronized with brain activity: 61 hours from 40 people.

[[Paper]](https://arxiv.org/abs/2506.01353)
[[OpenReview]](https://openreview.net/forum?id=DGcoJINQ7P)
[[Project page]](https://lin-nie.github.io/EgoBrain/)
[[EgoBrain on Hugging Face]](https://huggingface.co/datasets/ut-vision/EgoBrain)
[[EgoBrain-Mini on Hugging Face]](https://huggingface.co/datasets/ut-vision/EgoBrain-Mini)
[[EgoBrain-Mini on NEMAR]](https://nemar.org/dataset/nm000629)

This is the official toolkit for the EgoBrain dataset. It loads **EgoBrain-Mini**, aligns its
first-person video, EEG, IMU and audio in time, filters the known data issues, and provides the
subject-level splits.

[Nie Lin](https://lin-nie.github.io/), [Yansen Wang](https://victorywys.github.io/), [Dongqi Han](https://frosthan.github.io/), [Weibang Jiang](https://935963004.github.io/), [Jingyuan Li](https://christincha.github.io/), [Ryosuke Furuta](https://rfuruta.github.io/), [Yoichi Sato](https://sites.google.com/ut-vision.org/ysato/)\*, [Dongsheng Li](http://recmind.cn/)\* (\*co-corresponding authors).
"EgoBrain: Synergizing Minds and Eyes For Human Action Understanding", ICLR 2026.

<p align="center">
  <img src="assets/egobrain.png" alt="The recording setup: an EEG headset with a head-mounted camera, the first-person video and EEG it produces, and how one action is delimited" width="80%">
</p>

## The dataset

40 participants, seated at a desk, performed everyday actions: reading, writing, drawing, eating,
drinking, using a computer or a phone, playing cards, puzzles and games. Each wore a 32-channel EEG
headset (Emotiv FLEX 2) with a GoPro HERO12 mounted on it, and four IMUs on the wrists and upper
arms.

| Release | What it holds |
|---|---|
| [EgoBrain-Mini](https://huggingface.co/datasets/ut-vision/EgoBrain-Mini) | 1,562 sub-actions from all 40 participants: 1,482 actions in 29 classes, plus a calibration block at the start and end of each session. Each has the first-person video, EEG (raw and clean), the four IMUs and audio, all on one clock. Privacy-redacted. Also on [NEMAR](https://nemar.org/dataset/nm000629) in BIDS format (DOI [10.82901/nemar.nm000629](https://doi.org/10.82901/nemar.nm000629)). |
| [EgoBrain](https://huggingface.co/datasets/ut-vision/EgoBrain) | The full-length recordings, not cut into sub-actions: the EEG of the everyday-action phase, the 4K first-person video and the IMU logs. |

Both are gated on Hugging Face: request access on the dataset page and accept the terms.
[docs/dataset_structure.md](docs/dataset_structure.md) describes the files.

## Quickstart

**1. Install.** You need Python 3.8 or newer.

```bash
git clone https://github.com/ut-vision/EgoBrain.git
cd EgoBrain
pip install -e ".[download]"     # numpy, pandas, pyarrow, and huggingface_hub for step 2
```

**2. Download four subjects of EgoBrain-Mini.** First request access on the
[dataset page](https://huggingface.co/datasets/ut-vision/EgoBrain-Mini) and accept the terms. Then
log in once with `hf auth login`, and run in Python:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    "ut-vision/EgoBrain-Mini", repo_type="dataset", local_dir="EgoBrain-Mini",
    allow_patterns=["P0001/*", "P0002/*", "P0003/*", "P0035/*"],
    ignore_patterns=["*.mp4", "*/reports/*", "*/raw.npy", "*.wav"],
)
```

This is about 0.9 GB. Drop the last two ignore patterns to also get the raw EEG and the audio.

**3. Run the example.**

```bash
python examples/quickstart.py --root EgoBrain-Mini
```

It indexes the data, cuts one aligned 2-second window out of every modality, turns every 4-second
window into EEG band-power and IMU-motion features (dropping windows that hit a known issue), and
splits the windows by subject. Nothing is decoded or written to disk. It takes about a minute:

```
[1/4] index
  4 subjects, 156 segments (148 actions + 8 calibration), 7.36 h
  29 action classes; segment length 1.5-945.1 s
[2/4] one aligned window (P0001)
  segment   P0001_phase2_001_play-toy  (Play_II Toys, class 6, 564.8 s)
  window    t = 281.421-283.421 s from the segment start (Unix 1737260071.665-1737260073.665)
  EEG clean (32, 400) @ 200 Hz   EEG raw samples slice(72043, 72555, None) @ 256 Hz
  IMU imu_1 (     left wrist):  400 rows  (segment rate 198.6 Hz)
  IMU imu_2 ( left upper arm):  400 rows  (segment rate 198.6 Hz)
  IMU imu_3 (    right wrist):  392 rows  (segment rate 198.6 Hz)
  IMU imu_4 (right upper arm):  392 rows  (segment rate 198.5 Hz)
  video     ego.mp4 frames 8434-8493 (not decoded)
  known issues in this window: none
[3/4] 4-s windows every 4 s, EEG band power + IMU motion, subjects ['P0001', 'P0002', 'P0003', 'P0035']
  P0001: 1891 windows in 13.4 s
  P0002: 1693 windows in 8.5 s
  P0003: 679 windows in 3.6 s
  P0035: 2146 windows in 16.0 s
  2 segment(s) shorter than one window were skipped
  windows dropped by the default policy: none in these subjects
[4/4] subject-level split 'cross_scene'
  train: X (4263, 168), 29 classes, subjects ['P0001', 'P0002', 'P0003']
  test : X (2146, 168), 29 classes, subjects ['P0035']
  (add --baseline for a nearest-centroid smoke test on these features)
done in 42 s
```

Options: `--subjects` picks the subjects, `--split 5fold --fold 0` uses the other split,
`--window` and `--step` set the windows, and `--baseline` adds a nearest-centroid smoke test (a
smoke test, not a benchmark).

## Using the toolkit

```python
from egobrain_mini import Aligner, MiniDataset, quality, sliding_windows, split

ds = MiniDataset("EgoBrain-Mini")
ds.index                                   # one row per segment: labels, start_ts, duration_sec, path
seg = ds.segment("P0001_phase2_022_drink-water-b")
seg.label                                  # {'action': 'Drink Water', 'action_class': 26, ...}

eeg = seg.eeg("clean")                     # [32, T] at 200 Hz; seg.eeg("raw") is 256 Hz, in µV
imu = seg.imu(respaced=True)               # long table, with t = seconds from the segment start
audio, sr = seg.audio()                    # float32, 16 kHz

al = Aligner(seg, eeg="clean", imu=True, audio=True)
gaps = quality.imu_gaps(seg)
for t0, t1 in sliding_windows(seg.duration, length=2.0, step=1.0):
    issues = quality.window_issues(seg, t0, t1, imu_gaps=gaps)
    if quality.excluded(issues, uses_eeg=True, uses_imu=True):
        continue
    w = al.window(t0, t1)                  # w["eeg"] [32, 400], w["imu"], w["audio"] [32000], w["video_frames"]

split.get()                                # cross_scene: 34 train subjects, 6 test subjects from a different environment
split.get("5fold", fold=0)                 # 5-fold cross-subject: fold 0 is test, the other four folds train
```

- [docs/synchronization.md](docs/synchronization.md): how the modalities are aligned, and how to
  check it yourself.
- [docs/quality_flags.md](docs/quality_flags.md): the known data issues, and the default policy
  for dropping windows.
- [docs/faq.md](docs/faq.md): access, splits, IMU rates, licence and more.

## What is in this repository

| Path | Content |
|---|---|
| `egobrain_mini/` | The toolkit: `dataset.py` (loading), `align.py` (time-to-index conversion, `Aligner`, IMU re-spacing), `quality.py` (known issues), `split.py` and `splits/subject_splits.json` (subject splits) |
| `examples/quickstart.py` | The example above |
| `tools/verify_alignment.py` | The alignment check that ships with every subject of the release |
| `tests/test_offline.py` | Unit tests on synthetic data, no download needed: `python tests/test_offline.py` |
| `tests/selfcheck.py` | Checks a local copy against what the toolkit assumes, reading file headers only: `python tests/selfcheck.py --root EgoBrain-Mini`. On a partial download, the checks whose files you did not download are reported as skipped |
| `docs/` | Dataset structure, synchronization, quality flags, FAQ |

## Citation

If you use EgoBrain, please cite the paper:

```bibtex
@inproceedings{lin2026egobrain,
  title     = {EgoBrain: Synergizing Minds and Eyes For Human Action Understanding},
  author    = {Nie Lin and Yansen Wang and Dongqi Han and Weibang Jiang and
               Jingyuan Li and Ryosuke Furuta and Yoichi Sato and Dongsheng Li},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2506.01353}
}
```

If you used the NEMAR copy of EgoBrain-Mini, please cite it as well:

```bibtex
@misc{lin2026egobrainmini,
  title     = {{EgoBrain-Mini}: egocentric video, 32-channel {EEG}, wrist/arm {IMU} and audio
               during everyday actions (40 adults)},
  author    = {Nie Lin and Yansen Wang and Dongqi Han and Weibang Jiang and
               Jingyuan Li and Ryosuke Furuta and Yoichi Sato and Dongsheng Li},
  publisher = {NEMAR},
  version   = {v1.0.0},
  year      = {2026},
  doi       = {10.82901/nemar.nm000629},
  url       = {https://doi.org/10.82901/nemar.nm000629}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE). It contains no
third-party code; it depends on numpy, pandas and pyarrow, and optionally on huggingface_hub,
opencv-python and ffmpeg.

The data is not part of this repository. It is released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), together with the terms you accept
on Hugging Face: non-commercial research use, no redistribution, and no attempt to identify the
participants.

## Contact

Please open an issue, or contact Nie Lin (nielin@iis.u-tokyo.ac.jp). If you come across anything in
the data that may reveal a participant's private information, please email right away; the affected
video will be re-processed and re-uploaded.
