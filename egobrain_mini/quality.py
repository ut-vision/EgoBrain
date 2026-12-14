"""Known data issues, as published with EgoBrain-Mini, turned into per-window decisions.

Sources (all inside each segment folder):
  meta.json  eeg_quality_flags     EEG ranges with a known problem (signal_quality_poor,
                                   reference_contact_lost); rel_start / rel_end in seconds
  meta.json  clean_pad_back_sec    closing-calibration segments only: the last seconds of
                                   eeg/clean.npy repeat the final value (eeg/raw.npy is not affected)
  meta.json  imu_hz_per_device     per-sensor rate; a unit far below its siblings logged sparsely
  imu.parquet                      stretches with no IMU rows (``imu_gaps``); rows filled in at
                                   the segment edges (``is_padded``)
  video/redaction_windows.json     privacy blur / mute, and "not task data" / "interaction" marks

Nothing here changes data. ``window_issues`` reports what a window touches; ``excluded`` applies a
policy (``DEFAULT_POLICY`` unless you pass your own) to that report.
"""
from __future__ import annotations

import statistics
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .dataset import IMU_DEVICES, Segment

Interval = Tuple[float, float, str]

# Which issues drop a window, by what the model reads. Issues not listed are reported only.
DEFAULT_POLICY: Dict[str, Set[str]] = {
    # any model that reads EEG
    "eeg": {"eeg:signal_quality_poor", "eeg:reference_contact_lost", "eeg:clean_pad", "not_task"},
    # models that do not read EEG (video / audio / IMU only)
    "no_eeg": {"not_task"},
    # added on top of the above when the model reads IMU
    "imu": {"imu_gap"},
}


def redaction_kind(window: dict) -> str:
    """'privacy', 'not_task', 'interaction' or 'other', from the window's reason text."""
    reason = window.get("reason", "").lower()
    if reason.startswith("privacy"):
        return "privacy"
    if reason.startswith("not task"):
        return "not_task"
    if reason.startswith("interaction"):
        return "interaction"
    return "other"


def eeg_flags(seg: Segment) -> List[Interval]:
    """(rel_start, rel_end, issue) for every entry of meta.json's eeg_quality_flags."""
    return [(float(f["rel_start"]), float(f["rel_end"]), f["issue"])
            for f in seg.meta.get("eeg_quality_flags", [])]


def redaction_intervals(seg: Segment) -> List[dict]:
    """Time ranges from video/redaction_windows.json: t0, t1, kind, blur_video, mute_audio."""
    out = []
    for w in seg.redaction_windows():
        out.append({
            "t0": float(w["rel_start"]), "t1": float(w["rel_end"]), "kind": redaction_kind(w),
            "blur_video": bool(w.get("blur_video")), "mute_audio": bool(w.get("mute_audio")),
        })
    return out


def clean_pad_seconds(seg: Segment) -> float:
    """Seconds at the end of eeg/clean.npy that repeat the last value (0 for most segments)."""
    return float(seg.meta.get("clean_pad_back_sec", 0.0) or 0.0)


def slow_imu_devices(seg: Segment, ratio: float = 0.85) -> List[str]:
    """Devices whose rate is below ``ratio`` x the median of the other devices in this segment."""
    per = {d: hz for d, hz in (seg.meta.get("imu_hz_per_device") or {}).items() if hz}
    slow = []
    for dev, hz in per.items():
        others = [v for d, v in per.items() if d != dev]
        if others and hz < ratio * statistics.median(others):
            slow.append(dev)
    return sorted(slow)


def imu_gaps(seg: Segment, min_gap: float = 1.0, imu: Optional[pd.DataFrame] = None) -> List[Interval]:
    """Stretches of at least ``min_gap`` seconds in which an IMU sensor recorded nothing.

    Returns (t0, t1, device) in seconds from the segment start, sorted. A stretch at either end of
    the segment counts, and a sensor with no rows at all gives the whole segment. Rows filled in at
    the segment edges (``is_padded``) are not recorded data and do not close a gap.

    Pass ``imu`` (a table from ``Segment.imu()`` with all four devices, e.g. ``Aligner.imu``) to
    avoid reading imu.parquet again; otherwise only its device / ts / is_padded columns are read.
    """
    if imu is None:
        imu = seg.imu(columns=[])
    if "is_padded" in imu:
        imu = imu[~imu["is_padded"].astype(bool)]
    t_all = imu["ts"].to_numpy(dtype=float) - seg.start_ts
    dev_all = imu["device"].to_numpy()
    out: List[Interval] = []
    for dev in IMU_DEVICES:
        edges = np.r_[0.0, np.sort(t_all[dev_all == dev]), seg.duration]
        for i in np.flatnonzero(np.diff(edges) >= min_gap):
            out.append((float(edges[i]), float(edges[i + 1]), dev))
    return sorted(out)


def _overlaps(t0: float, t1: float, a: float, b: float) -> bool:
    return t0 < b and t1 > a


def window_issues(seg: Segment, t0: float, t1: float, eeg_kind: str = "clean",
                  imu_gaps: Optional[Iterable[Interval]] = None) -> Set[str]:
    """Everything known about [t0, t1) (seconds from the segment start).

    eeg:<issue>      overlaps an eeg_quality_flags range
    eeg:clean_pad    reaches into the repeated tail of eeg/clean.npy (only when eeg_kind='clean')
    not_task         overlaps a "not task data" window (subject off task or interrupted)
    interaction      overlaps an "interaction" mark (another person involved)
    video_redacted   overlaps a blurred or blacked-out video range
    audio_muted      overlaps a muted audio range
    imu_gap          overlaps a stretch without IMU rows; only checked when you pass
                     ``imu_gaps=quality.imu_gaps(seg)``, because finding gaps reads imu.parquet
    calibration      the segment is a calibration segment, not an action
    """
    issues: Set[str] = set()
    if not seg.is_task:
        issues.add("calibration")
    for a, b, issue in eeg_flags(seg):
        if _overlaps(t0, t1, a, b):
            issues.add(f"eeg:{issue}")
    pad = clean_pad_seconds(seg)
    if eeg_kind == "clean" and pad > 0 and t1 > seg.duration - pad:
        issues.add("eeg:clean_pad")
    for w in redaction_intervals(seg):
        if not _overlaps(t0, t1, w["t0"], w["t1"]):
            continue
        if w["kind"] in ("not_task", "interaction"):
            issues.add(w["kind"])
        if w["blur_video"]:
            issues.add("video_redacted")
        if w["mute_audio"]:
            issues.add("audio_muted")
    for a, b, _device in imu_gaps or ():
        if _overlaps(t0, t1, a, b):
            issues.add("imu_gap")
            break
    return issues


def excluded(issues: Iterable[str], uses_eeg: bool = True, uses_imu: bool = False,
             policy: Optional[Dict[str, Set[str]]] = None) -> bool:
    """True if any issue is in the policy's drop list for this use."""
    policy = DEFAULT_POLICY if policy is None else policy
    drop = set(policy["eeg" if uses_eeg else "no_eeg"])
    if uses_imu:
        drop |= set(policy.get("imu", ()))
    return bool(set(issues) & drop)
