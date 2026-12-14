#!/usr/bin/env python
"""EgoBrain-Mini quickstart: index -> one aligned window -> windows + features -> subject split.

Reads meta.json, eeg/clean.npy, imu/imu.parquet and, for one segment, audio/ego.wav. Videos are
not needed and nothing is decoded or written. Takes about a minute on four subjects.

    python examples/quickstart.py --root EgoBrain-Mini
    python examples/quickstart.py --root EgoBrain-Mini --subjects P0001 P0002 P0003 P0035
"""
from __future__ import annotations

import argparse
import collections
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # run from a checkout
from egobrain_mini import IMU_DEVICES, IMU_PLACEMENT, Aligner, MiniDataset, quality, sliding_windows, split  # noqa: E402
from egobrain_mini.align import eeg_slice  # noqa: E402

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
IMU_COLS = ["AccX_g", "AccY_g", "AccZ_g", "GyroX_dps", "GyroY_dps", "GyroZ_dps"]


def eeg_band_power(x: np.ndarray, fs: float) -> np.ndarray:
    """log mean power per channel and band -> [32 * 5]."""
    x = x - x.mean(axis=1, keepdims=True)
    spec = np.abs(np.fft.rfft(x * np.hanning(x.shape[1]), axis=1)) ** 2
    f = np.fft.rfftfreq(x.shape[1], 1.0 / fs)
    bp = np.stack([spec[:, (f >= lo) & (f < hi)].mean(axis=1) for lo, hi in BANDS.values()], axis=1)
    return np.log(bp + 1e-12).ravel()


def imu_motion(rows) -> np.ndarray:
    """Per device: std of acceleration magnitude, mean of angular speed -> [4 * 2]."""
    out = []
    for dev in IMU_DEVICES:
        g = rows[rows["device"] == dev]
        if len(g) < 2:
            out += [np.nan, np.nan]
            continue
        acc = np.sqrt(g["AccX_g"] ** 2 + g["AccY_g"] ** 2 + g["AccZ_g"] ** 2)
        gyr = np.sqrt(g["GyroX_dps"] ** 2 + g["GyroY_dps"] ** 2 + g["GyroZ_dps"] ** 2)
        out += [float(acc.std()), float(gyr.mean())]
    return np.array(out)


def pick_subjects(ds: MiniDataset, wanted, sp: dict):
    have = set(ds.subjects())
    if wanted:
        missing = [s for s in wanted if s not in have]
        if missing:
            sys.exit(f"not found under --root: {missing}")
        return list(wanted)
    train = [s for s in sp["train"] if s in have][:3]
    test = [s for s in sp["test"] if s in have][:1]
    chosen = train + test
    return chosen if chosen else sorted(have)[:4]


def step1_index(ds: MiniDataset) -> None:
    ix = ds.index
    task = ix[ix["category"] == "task"]
    print(f"  {ix['subject_id'].nunique()} subjects, {len(ix)} segments "
          f"({len(task)} actions + {len(ix) - len(task)} calibration), "
          f"{ix['duration_sec'].sum() / 3600:.2f} h")
    print(f"  {task['action_class'].nunique()} action classes; segment length "
          f"{ix['duration_sec'].min():.1f}-{ix['duration_sec'].max():.1f} s")


def step2_one_window(ds: MiniDataset, subject: str) -> None:
    segs = [s for s in ds.segments([subject]) if s.duration >= 12]
    seg = segs[0]
    al = Aligner(seg, eeg="clean", imu=True, audio=seg.has("audio/ego.wav"))
    t0 = round(seg.duration / 2 - 1.0, 3)
    t1 = t0 + 2.0
    w = al.window(t0, t1)
    print(f"  segment   {seg.segment_id}  ({seg.label['action']}, class {seg.label['action_class']}, "
          f"{seg.duration:.1f} s)")
    print(f"  window    t = {t0:.3f}-{t1:.3f} s from the segment start "
          f"(Unix {seg.start_ts + t0:.3f}-{seg.start_ts + t1:.3f})")
    print(f"  EEG clean {w['eeg'].shape} @ {w['eeg_rate']:.0f} Hz   "
          f"EEG raw samples {eeg_slice(t0, t1, 'raw')} @ 256 Hz")
    for dev in IMU_DEVICES:
        n = int((w["imu"]["device"] == dev).sum())
        print(f"  IMU {dev} ({IMU_PLACEMENT[dev]:>15}): {n:4d} rows  (segment rate {seg.imu_rate(dev):.1f} Hz)")
    if "audio" in w:
        print(f"  audio     {w['audio'].shape} @ {w['audio_rate']} Hz")
    print(f"  video     ego.mp4 frames {w['video_frames'].start}-{w['video_frames'].stop - 1} "
          f"(not decoded)")
    print(f"  known issues in this window: {sorted(quality.window_issues(seg, t0, t1)) or 'none'}")


def step3_features(ds: MiniDataset, subjects, length: float, step: float):
    X, y, groups = [], [], []
    dropped = collections.Counter()
    short = 0
    for subj in subjects:
        t_subj = time.time()
        n_before = len(y)
        for seg in ds.segments([subj]):
            wins = sliding_windows(seg.duration, length, step)
            if not wins:
                short += 1
                continue
            al = Aligner(seg, eeg="clean", imu=True, imu_columns=IMU_COLS)
            eeg = np.asarray(al.eeg)  # read the segment's EEG once
            gaps = quality.imu_gaps(seg, imu=al.imu)  # stretches with no IMU rows
            for t0, t1 in wins:
                issues = quality.window_issues(seg, t0, t1, imu_gaps=gaps)
                if quality.excluded(issues, uses_eeg=True, uses_imu=True):
                    for i in sorted(issues):
                        dropped[i] += 1
                    continue
                s = eeg_slice(t0, t1, "clean", eeg.shape[1])
                feats = np.r_[eeg_band_power(eeg[:, s], 200.0), imu_motion(al.imu_window(t0, t1))]
                X.append(feats)
                y.append(seg.label["action_class"])
                groups.append(subj)
        print(f"  {subj}: {len(y) - n_before} windows in {time.time() - t_subj:.1f} s")
    if short:
        print(f"  {short} segment(s) shorter than one window were skipped")
    print("  windows dropped by the default policy: "
          + (", ".join(f"{k} {v}" for k, v in dropped.most_common()) or "none in these subjects"))
    return np.array(X), np.array(y), np.array(groups)


def step4_split(X, y, groups, sp: dict, baseline: bool) -> None:
    side_of = {s: k for k, subjects in sp.items() for s in subjects}
    sides = np.array([side_of[g] for g in groups])
    for k in ("train", "test"):
        m = sides == k
        subj = sorted({str(g) for g in groups[m]})
        print(f"  {k:5s}: X {X[m].shape}, {len(np.unique(y[m])):2d} classes, subjects {subj or '-'}")
    if not baseline:
        print("  (add --baseline for a nearest-centroid smoke test on these features)")
        return
    tr = sides == "train"
    te = sides == "test"
    if not tr.any() or not te.any():
        print("  (need at least one train and one test subject for the smoke test)")
        return
    mu = np.nanmean(X[tr], axis=0)
    Xf = np.where(np.isnan(X), mu, X)
    sd = Xf[tr].std(axis=0) + 1e-9
    Z = (Xf - mu) / sd
    classes = np.unique(y[tr])
    cent = np.stack([Z[tr][y[tr] == c].mean(axis=0) for c in classes])
    pred = classes[np.argmin(((Z[te][:, None, :] - cent[None]) ** 2).sum(-1), axis=1)]
    acc = float((pred == y[te]).mean())
    majority = classes[np.argmax([(y[tr] == c).sum() for c in classes])]
    base = float((y[te] == majority).mean())
    unseen = float((~np.isin(y[te], classes)).mean())
    print(f"  nearest-centroid accuracy on held-out subjects: {acc:.3f}  "
          f"(majority-class baseline {base:.3f}; {len(classes)} classes in train"
          + (f"; {unseen:.0%} of test windows have a class never seen in train" if unseen else "")
          + ") -- a smoke test, not a benchmark")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("EGOBRAIN_MINI_ROOT"),
                    help="folder that contains P0001/ ... (or set EGOBRAIN_MINI_ROOT)")
    ap.add_argument("--subjects", nargs="*", help="default: 3 train + 1 test subject of the split")
    ap.add_argument("--split", default=split.default(), choices=split.names())
    ap.add_argument("--fold", type=int, default=None, help="test fold, for 5fold (default 0)")
    ap.add_argument("--window", type=float, default=4.0, help="window length in seconds")
    ap.add_argument("--step", type=float, default=4.0, help="window step in seconds")
    ap.add_argument("--baseline", action="store_true", help="also run a nearest-centroid smoke test")
    args = ap.parse_args()
    if not args.root:
        ap.error("--root is required (or set EGOBRAIN_MINI_ROOT)")
    if "folds" in split.describe(args.split) and args.fold is None:
        args.fold = 0

    t_all = time.time()
    ds = MiniDataset(args.root)
    sp = split.get(args.split, args.fold)
    subjects = pick_subjects(ds, args.subjects, sp)

    print("[1/4] index")
    step1_index(ds)
    print(f"[2/4] one aligned window ({subjects[0]})")
    step2_one_window(ds, subjects[0])
    print(f"[3/4] {args.window:g}-s windows every {args.step:g} s, EEG band power + IMU motion, "
          f"subjects {subjects}")
    X, y, groups = step3_features(ds, subjects, args.window, args.step)
    fold = "" if args.fold is None else f", test fold {args.fold}"
    print(f"[4/4] subject-level split '{args.split}'{fold}")
    step4_split(X, y, groups, sp, args.baseline)
    print(f"done in {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()
