#!/usr/bin/env python
"""Check a local EgoBrain-Mini copy against what this toolkit assumes. Reads file headers only.

    python tests/selfcheck.py --root /path/to/EgoBrain-Mini [--subjects P0001 P0002]

Every check prints how many segments it measured; a check that measured nothing FAILS.
Every check also runs a control -- the same test with a deliberate error -- which must fail
on most segments; if it does not, the check could not have caught anything and is reported
as BROKEN. A check is SKIPPED instead only when its files are not in your copy at all (for
example a download without eeg/raw.npy), which is confirmed by looking for them on disk.
Exit status is 0 only if every check that ran passes and every control fails as it should.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egobrain_mini import AUDIO_RATE, EEG_RATE, VIDEO_FPS, MiniDataset, quality, sliding_windows  # noqa: E402
from egobrain_mini.align import audio_slice, eeg_slice, video_frames  # noqa: E402

FULL_RELEASE = {"subjects": 40, "segments": 1562, "eeg_flagged_segments": 47, "with_redaction_file": 131}
CONTROL_MIN_FAIL = 0.9  # a control must fail on at least this share of the segments it measured
# the file each check needs; such a check is skipped when no segment of the copy has the file
NEEDS = {"eeg_clean": "eeg/clean.npy", "eeg_raw": "eeg/raw.npy", "audio": "audio/ego.wav",
         "video": "video/ego.json", "imu": "imu/imu.parquet", "windows": "eeg/clean.npy"}


class Check:
    def __init__(self, name: str, what: str):
        self.name, self.what = name, what
        self.n = self.bad = 0
        self.ctrl_n = self.ctrl_fail = 0
        self.examples = []

    def record(self, ok: bool, seg_id: str, detail: str = "") -> None:
        self.n += 1
        if not ok:
            self.bad += 1
            if len(self.examples) < 3:
                self.examples.append(f"{seg_id} {detail}")

    def control(self, failed: bool) -> None:
        self.ctrl_n += 1
        self.ctrl_fail += int(failed)

    def verdict(self) -> str:
        if self.n == 0:
            return "FAIL (measured nothing)"
        if self.bad:
            return f"FAIL ({self.bad}/{self.n})"
        if self.ctrl_n == 0 or self.ctrl_fail < CONTROL_MIN_FAIL * self.ctrl_n:
            return f"BROKEN (control failed on only {self.ctrl_fail}/{self.ctrl_n})"
        return "PASS"


def on_disk(root: str, subjects, rel: str) -> bool:
    """True if any segment folder of these subjects holds ``rel`` (found independently of Segment.has)."""
    return any(glob.glob(os.path.join(root, s, "segments", "*", "*", rel)) for s in subjects)


def any_meta_mentions(root: str, subjects, key: str) -> bool:
    """True if any meta.json of these subjects contains ``key`` (a plain text search)."""
    for s in subjects:
        for p in glob.glob(os.path.join(root, s, "segments", "*", "*", "meta.json")):
            with open(p, encoding="utf-8") as f:
                if f'"{key}"' in f.read():
                    return True
    return False


def length_ok(n: int, duration: float, rate: float, tol: float) -> bool:
    return abs(n - duration * rate) <= tol


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("EGOBRAIN_MINI_ROOT"))
    ap.add_argument("--subjects", nargs="*")
    args = ap.parse_args()
    if not args.root:
        ap.error("--root is required (or set EGOBRAIN_MINI_ROOT)")

    ds = MiniDataset(args.root)
    ix = ds.index if not args.subjects else ds.index[ds.index["subject_id"].isin(args.subjects)]
    segs = [ds.segment(s) for s in ix["segment_id"]]
    audio_tol = 2 * AUDIO_RATE / VIDEO_FPS  # audio is cut on video-frame boundaries: +-2 frames (~67 ms)

    C = {
        "meta": Check("meta", "end_ts - start_ts == duration_sec; task segments carry a label"),
        "eeg_clean": Check("eeg_clean", "clean.npy is [32, duration x 200 +- 1]   (control: 199 Hz)"),
        "eeg_raw": Check("eeg_raw", "raw.npy is [32, duration x 256 +- 1]     (control: 255 Hz)"),
        "audio": Check("audio", "ego.wav has duration x 16000 +- 2 video frames of samples (control: 15900 Hz)"),
        "video": Check("video", "ego.json frames == duration x 30000/1001 +- 1.5 (control: 29 fps)"),
        "imu": Check("imu", "imu.parquet ts lies inside [start_ts, end_ts] (control: the next segment's interval)"),
        "windows": Check("windows", "1-s sliding windows fit EEG and video exactly, audio within 2 frames (control: EEG read as 210 Hz)"),
    }
    prev = None
    for seg in segs:
        m, sid, d = seg.meta, seg.segment_id, seg.duration
        C["meta"].record(abs((m["end_ts"] - m["start_ts"]) - d) < 1e-3
                         and (not seg.is_task or 0 <= int(m.get("action_class", -1)) <= 28), sid)
        C["meta"].control(abs((m["end_ts"] - m["start_ts"]) - (d + 0.5)) >= 1e-3)
        shapes = {}
        for kind, wrong, key in (("clean", 199.0, "eeg_clean"), ("raw", 255.0, "eeg_raw")):
            if seg.has(f"eeg/{kind}.npy"):
                ch, n = seg.eeg_shape(kind)
                shapes[kind] = n
                C[key].record(ch == 32 and length_ok(n, d, EEG_RATE[kind], 1.0), sid, f"shape ({ch}, {n}), d={d:.3f}")
                if d > 2:
                    C[key].control(not length_ok(n, d, wrong, 1.0))
        if seg.has("audio/ego.wav"):
            n = seg.audio_frames()
            shapes["audio"] = n
            C["audio"].record(length_ok(n, d, AUDIO_RATE, audio_tol), sid, f"{n} samples, d={d:.3f}")
            if d > 15:
                C["audio"].control(not length_ok(n, d, 15900, audio_tol))
        if seg.has("video/ego.json"):
            n = seg.video_frame_count()
            shapes["video"] = n
            C["video"].record(length_ok(n, d, VIDEO_FPS, 1.5), sid, f"{n} frames, d={d:.3f}")
            if d > 2:
                C["video"].control(not length_ok(n, d, 29.0, 1.5))
        if seg.has("imu/imu.parquet"):
            md = pq.ParquetFile(seg._file("imu/imu.parquet")).metadata
            col = md.schema.names.index("ts")
            lo = min(md.row_group(i).column(col).statistics.min for i in range(md.num_row_groups))
            hi = max(md.row_group(i).column(col).statistics.max for i in range(md.num_row_groups))
            C["imu"].record(md.num_rows > 0 and lo >= seg.start_ts - 1e-3 and hi <= seg.end_ts + 1e-3,
                            sid, f"ts {lo:.3f}-{hi:.3f} vs {seg.start_ts:.3f}-{seg.end_ts:.3f}")
            if prev is not None and prev.subject_id == seg.subject_id:
                C["imu"].control(not (lo >= prev.start_ts - 1e-3 and hi <= prev.end_ts + 1e-3))
        if d >= 2 and "clean" in shapes:
            ok, over = True, False
            for t0, t1 in sliding_windows(d, 1.0, 1.0):
                if eeg_slice(t0, t1, "clean").stop > shapes["clean"]:
                    ok = False
                if "raw" in shapes and eeg_slice(t0, t1, "raw").stop > shapes["raw"]:
                    ok = False
                if "audio" in shapes and audio_slice(t0, t1).stop > shapes["audio"] + audio_tol:
                    ok = False
                if "video" in shapes and video_frames(t0, t1).stop > shapes["video"]:
                    ok = False
                if int(round(t1 * 210.0)) > shapes["clean"]:
                    over = True
            C["windows"].record(ok, sid)
            if d > 21:  # long enough that the last 1-s window ends past T at 210 Hz
                C["windows"].control(over)
        prev = seg

    # the quality policy must act where the data says there is a problem, and only there
    flagged = [s for s in segs if s.meta.get("eeg_quality_flags")]
    with_red = [s for s in segs if s.has("video/redaction_windows.json")]
    q = Check("policy", "windows inside an EEG flag are dropped for EEG use (control: kept without EEG use)")
    for seg in flagged:
        for a, b, _ in quality.eeg_flags(seg):
            if b - a < 1.0:
                continue
            t0 = a + (b - a - 1.0) / 2
            issues = quality.window_issues(seg, t0, t0 + 1.0)
            q.record(quality.excluded(issues, uses_eeg=True), seg.segment_id, str(sorted(issues)))
            if "not_task" not in issues:  # those are dropped for every use, so they say nothing here
                q.control(not quality.excluded(issues, uses_eeg=False))
    C["policy"] = q

    print(f"root {ds.root}: {ix['subject_id'].nunique()} subjects, {len(segs)} segments, "
          f"{len(flagged)} with eeg_quality_flags, {len(with_red)} with redaction_windows.json")
    full = ix["subject_id"].nunique() == FULL_RELEASE["subjects"]
    counts_ok = True
    if full:
        got = {"subjects": ix["subject_id"].nunique(), "segments": len(segs),
               "eeg_flagged_segments": len(flagged), "with_redaction_file": len(with_red)}
        counts_ok = got == FULL_RELEASE
        print(f"  release counts {'match' if counts_ok else 'DIFFER: ' + str(got)} {FULL_RELEASE}")
    subjects = sorted(ix["subject_id"].unique())
    skipped = {}
    for name, rel in NEEDS.items():
        if C[name].n == 0 and not on_disk(ds.root, subjects, rel):
            skipped[name] = f"no {rel} in this copy"
    if C["policy"].n == 0 and not any_meta_mentions(ds.root, subjects, "eeg_quality_flags"):
        skipped["policy"] = "no segment with eeg_quality_flags in this copy"
    failed = not counts_ok
    if len(set(NEEDS) - set(skipped)) == 0:
        print("  FAIL: no data files found next to the meta.json files")
        failed = True
    for c in C.values():
        v = "SKIPPED" if c.name in skipped else c.verdict()
        failed |= c.name not in skipped and v != "PASS"
        why = f"  [{skipped[c.name]}]" if c.name in skipped else ""
        print(f"  {v:<34} {c.name:<10} measured {c.n:5d}  control {c.ctrl_fail}/{c.ctrl_n}  -- {c.what}{why}")
        for e in c.examples:
            print(f"        e.g. {e}")
    note = f" ({len(skipped)} skipped: their files are not in this copy)" if skipped and not failed else ""
    print("SELF-CHECK", "FAILED" if failed else "PASSED" + note)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
