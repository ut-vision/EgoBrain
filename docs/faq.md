# FAQ

**Which release should I use?**
EgoBrain-Mini, for most work: it is cut into sub-actions, synchronized, labelled and
privacy-redacted, and the toolkit reads it directly. Use the full EgoBrain release if you need
the 4K egocentric video or the recordings at full length. See [dataset_structure.md](dataset_structure.md).

**How do I get access?**
Both Hugging Face repositories are gated. Open the dataset page, fill in the form and accept the
terms; each request is reviewed by hand. Then log in once on your machine with a Hugging Face
token (`hf auth login`), or set the `HF_TOKEN` environment variable.

**Do I need the videos?**
Not for EEG, IMU or audio work. The quickstart downloads four subjects without the videos, the
raw EEG and the audio, which is about 0.9 GB. Video frames are only needed for
`Segment.read_frames()` and `tools/verify_alignment.py`'s motion check.

**Can I use the toolkit with the full release?**
No. The toolkit reads the EgoBrain-Mini layout. The full release holds the recordings at full length, not cut into
sub-actions; its dataset card describes its layout.

**Which split should I use?**
`cross_scene`, the default, is a cross-subject & cross-scene split: the 34 subjects recorded in
one environment are train, and the 6 recorded in a different environment (P0035–P0040) are test.
These are the same 6 test subjects as in the paper's cross-subject & cross-scene setting.
`5fold` is a 5-fold cross-subject split in which every fold has four subjects from each IMU-rate
group; fold k is test and the other four folds are train. Both put all of a subject's segments
on the same side. There is no validation split: if you tune hyperparameters, hold out subjects
from train, never from test.

```python
from egobrain_mini import split
split.get()                    # cross_scene
split.get("5fold", fold=0)     # fold 0 is test, the other four folds train
```

**Why does the IMU rate differ between subjects?**
The early sessions (P0002–P0021) logged at about 10 Hz; the others at about 200 Hz. In six subjects
one sensor also logged slower than the other three. Use the timestamps rather than a fixed rate;
see [quality_flags.md](quality_flags.md).

**What are the calibration segments?**
Every session starts and ends with a calibration block (`setup-calibration`,
`closing-calibration`). They have `category: "auxiliary"` and no action label, and
`ds.segments()` leaves them out unless you pass `tasks_only=False`.

**Why are some segments so short?**
A segment runs from the task prompt to the participant's end click, so lengths range from 0.3 s to
17.6 min. `sliding_windows()` returns no window for a segment shorter than the window.

**How can I check the synchronization myself?**
Run `tools/verify_alignment.py` on a subject folder; see [synchronization.md](synchronization.md).

**Is there a BIDS version?**
Yes: EgoBrain-Mini is on [NEMAR](https://nemar.org/dataset/nm000629) in BIDS format, with the DOI
[10.82901/nemar.nm000629](https://doi.org/10.82901/nemar.nm000629).

**I found something in the data that may reveal a participant's private information.**
Please email nielin@iis.u-tokyo.ac.jp right away; the affected video will be re-processed and
re-uploaded.

**What licence applies?**
The toolkit's code is under the MIT License. The data is under CC BY-NC 4.0 together with the terms
you accept on Hugging Face: research use only, no redistribution, and no attempt to identify the
participants.
