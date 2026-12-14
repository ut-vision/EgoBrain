"""Unit tests on synthetic data -- no download needed.

    python tests/test_offline.py        (or: python -m pytest tests/)
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import wave

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egobrain_mini import IMU_DEVICES, Aligner, MiniDataset, quality, respace, sliding_windows, split  # noqa: E402
from egobrain_mini.align import eeg_slice, imu_between, index_range, video_frames  # noqa: E402

START = 1_700_000_000.0


def make_segment(root: str, seg_id: str = "P0099_phase2_001_drink-water-a", duration: float = 20.0,
                 flags=None, redaction=None, clean_pad: float = 0.0, imu_gap=None) -> str:
    """A fake segment in the release layout, with a recognisable signal in every modality."""
    subj = seg_id.split("_")[0]
    d = os.path.join(root, subj, "segments", "phase2", seg_id)
    for sub in ("eeg", "imu", "audio", "video"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    meta = {"segment_id": seg_id, "subject_id": subj, "phase": "Phase_2", "sequence": 1, "category": "task",
            "start_ts": START, "end_ts": START + duration, "duration_sec": duration,
            "verb": "Drink", "verb_class": 9, "noun": "Water", "noun_class": 26, "action": "Drink Water",
            "action_class": 26, "imu_hz": 100.0,
            "imu_hz_per_device": {"imu_1": 100.0, "imu_2": 100.0, "imu_3": 40.0, "imu_4": 100.0}}
    if flags:
        meta["eeg_quality_flags"] = flags
    if clean_pad:
        meta["clean_pad_back_sec"] = clean_pad
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    for kind, fs in (("clean", 200.0), ("raw", 256.0)):
        n = int(round(duration * fs))
        x = np.tile((np.arange(n) / fs).astype(np.float32), (32, 1))  # every sample holds its own time
        np.save(os.path.join(d, "eeg", f"{kind}.npy"), x)
    rows = []
    for dev, hz in meta["imu_hz_per_device"].items():
        t = np.arange(0, duration, 1.0 / hz)
        batched = np.floor(t / 0.04) * 0.04          # stamped in 40-ms batches, like the logger
        if imu_gap is not None:                      # nothing recorded in [a, b), on every device
            batched = batched[(batched < imu_gap[0]) | (batched >= imu_gap[1])]
        for tb in batched:
            rows.append({"device": dev, "ts": START + tb, "AccX_g": tb, "is_padded": False})
    pd.DataFrame(rows).to_parquet(os.path.join(d, "imu", "imu.parquet"))
    with wave.open(os.path.join(d, "audio", "ego.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(np.zeros(int(duration * 16000), "<i2").tobytes())
    n_frames = int(round(duration * 30000 / 1001))
    json.dump([{"chapter": "GX010001.MP4", "start_frame": 100, "end_frame": 100 + n_frames, "fps": 30000 / 1001}],
              open(os.path.join(d, "video", "ego.json"), "w"))
    if redaction is not None:
        json.dump(redaction, open(os.path.join(d, "video", "redaction_windows.json"), "w"))
    return d


def test_index_range_equal_lengths():
    lengths = {index_range(t0, t0 + 2.0, 200.0).stop - index_range(t0, t0 + 2.0, 200.0).start
               for t0 in np.linspace(0, 10, 997)}
    assert lengths == {400}
    assert index_range(9.0, 11.0, 200.0, n=2000) == slice(1800, 2000)      # clipped at the end
    assert video_frames(0.0, 1.0) == range(0, 30)


def test_sliding_windows():
    w = sliding_windows(10.0, 4.0, 2.0)
    assert w == [(0.0, 4.0), (2.0, 6.0), (4.0, 8.0), (6.0, 10.0)]
    assert sliding_windows(3.9, 4.0, 1.0) == []                             # control: does not fit
    assert all(t1 <= 10.0 for _, t1 in sliding_windows(10.0, 1.0, 0.3))


def test_respace():
    ts = np.array([0.0, 0.0, 0.0, 0.04, 0.04, 0.04, 0.08, 0.08])
    out = respace(ts, imu_hz=75.0)
    assert np.all(np.diff(out) > 0)                                          # strictly increasing
    assert out[0] == 0.0 and out[3] == 0.04 and out[6] == 0.08               # batch starts kept
    assert np.isclose(out[7] - out[6], 1 / 75.0)                             # last batch at imu_hz
    assert np.any(np.diff(ts) == 0)                                          # control: input was batched


def test_dataset_and_aligner():
    with tempfile.TemporaryDirectory() as root:
        make_segment(root)
        ds = MiniDataset(root)
        assert len(ds) == 1 and ds.subjects() == ["P0099"]
        seg = ds.segments()[0]
        assert seg.label["action_class"] == 26 and seg.is_task
        al = Aligner(seg, eeg="clean", imu=True, audio=True)
        w = al.window(5.0, 7.0)
        assert w["eeg"].shape == (32, 400) and w["complete"]
        # the EEG array holds its own time: the window starts exactly at t0
        assert abs(float(w["eeg"][0, 0]) - 5.0) < 1e-6 and abs(float(w["eeg"][0, -1]) - (7.0 - 1 / 200)) < 1e-6
        assert w["audio"].shape == (32000,)
        assert w["video_frames"] == range(149, 209)
        # binary-search lookup == plain mask, per device
        ref = imu_between(al.imu, 5.0, 7.0)
        assert w["imu"].index.sort_values().equals(ref.index.sort_values()) and len(ref) > 0
        assert set(w["imu"]["device"]) == {"imu_1", "imu_2", "imu_3", "imu_4"}
        # control: a window at another time gives different EEG values
        assert abs(float(al.window(6.0, 8.0)["eeg"][0, 0]) - 5.0) > 0.5
        rs = seg.imu(respaced=True)
        for dev, g in rs.groupby("device"):
            assert np.all(np.diff(g["ts"].to_numpy()) > 0), dev
        assert quality.slow_imu_devices(seg) == ["imu_3"]


def test_quality_policy():
    flags = [{"rel_start": 2.0, "rel_end": 6.0, "issue": "reference_contact_lost", "description": "", "evidence": ""}]
    red = [{"rel_start": 10.0, "rel_end": 12.0, "blur_video": False, "mute_audio": False,
            "reason": "not task data (video/audio kept as recorded) -- subject left the task"},
           {"rel_start": 14.0, "rel_end": 15.0, "blur_video": True, "mute_audio": True,
            "reason": "privacy redaction (personally identifiable information was briefly visible)"}]
    with tempfile.TemporaryDirectory() as root:
        make_segment(root, flags=flags, redaction=red, clean_pad=0.5)
        seg = MiniDataset(root).segments()[0]
        assert quality.window_issues(seg, 3.0, 4.0) == {"eeg:reference_contact_lost"}
        assert quality.excluded(quality.window_issues(seg, 3.0, 4.0), uses_eeg=True)
        assert not quality.excluded(quality.window_issues(seg, 3.0, 4.0), uses_eeg=False)
        assert quality.window_issues(seg, 7.0, 8.0) == set()                  # control: clean window
        assert quality.excluded(quality.window_issues(seg, 10.5, 11.0), uses_eeg=False)
        assert quality.window_issues(seg, 14.2, 14.8) == {"video_redacted", "audio_muted"}
        assert "eeg:clean_pad" in quality.window_issues(seg, 19.0, 20.0)
        assert "eeg:clean_pad" not in quality.window_issues(seg, 19.0, 20.0, eeg_kind="raw")


def test_imu_gaps():
    with tempfile.TemporaryDirectory() as root:
        make_segment(root, imu_gap=(8.0, 11.0))
        seg = MiniDataset(root).segments()[0]
        gaps = quality.imu_gaps(seg)
        assert sorted(d for _, _, d in gaps) == sorted(IMU_DEVICES)            # one gap per device
        assert all(7.9 < a < 8.0 and 11.0 - 1e-3 < b < 11.05 for a, b, _ in gaps), gaps
        al = Aligner(seg, eeg=None, imu=True)
        assert quality.imu_gaps(seg, imu=al.imu) == gaps                      # same from a loaded table
        assert len(al.window(8.5, 10.5)["imu"]) == 0
        assert "imu_gap" in quality.window_issues(seg, 8.5, 10.5, imu_gaps=gaps)
        assert "imu_gap" not in quality.window_issues(seg, 8.5, 10.5)         # only checked when asked
        assert "imu_gap" not in quality.window_issues(seg, 3.0, 5.0, imu_gaps=gaps)   # control
        assert quality.excluded({"imu_gap"}, uses_eeg=False, uses_imu=True)
        assert quality.excluded({"imu_gap"}, uses_eeg=True, uses_imu=True)
        assert not quality.excluded({"imu_gap"}, uses_eeg=True)               # dropped only for IMU use
    with tempfile.TemporaryDirectory() as root:
        make_segment(root)                                                    # control: no gap, and the
        assert quality.imu_gaps(MiniDataset(root).segments()[0]) == []        # 40-Hz unit is not one


def test_splits():
    every = {f"P{n:04d}" for n in range(1, 41)}
    assert split.default() == "cross_scene" and split.names() == ["5fold", "cross_scene"]
    a = split.get()
    assert a == split.get("cross_scene") and sorted(a) == ["test", "train"]
    assert set(a["train"]) | set(a["test"]) == every and not set(a["train"]) & set(a["test"])
    assert a["train"] == [f"P{n:04d}" for n in range(1, 35)]
    assert a["test"] == ["P0035", "P0036", "P0037", "P0038", "P0039", "P0040"]
    tested = []
    for k in range(5):
        b = split.get("5fold", fold=k)
        assert sorted(b) == ["test", "train"] and len(b["test"]) == 8 and len(b["train"]) == 32
        assert set(b["train"]) | set(b["test"]) == every and not set(b["train"]) & set(b["test"])
        tested += b["test"]
    assert sorted(tested) == sorted(every)                    # every subject is tested exactly once
    assert all("val" not in spec for spec in split._load()["splits"].values())   # no validation side
    assert split.side("P0038") == "test" and split.side("P0012") == "train"
    assert split.side("P0022") == "train"                     # every subject outside test is train
    assert split.side("P0001", "5fold", fold=0) == "test"
    assert split.side("P0003", "5fold", fold=0) == "train"    # fold 1, like every other fold, is train
    try:
        split.get("5fold")
    except ValueError:
        pass
    else:
        raise AssertionError("a k-fold split without fold= must raise")


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
