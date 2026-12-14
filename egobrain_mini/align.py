"""Time alignment inside one segment.

Every file of a segment covers the same interval [start_ts, end_ts] on one shared clock (the
EEG's), so aligning the modalities is a matter of turning a time ``t`` -- seconds from the
segment start -- into each file's own index:

    EEG clean   sample = floor(t * 200)
    EEG raw     sample = floor(t * 256)
    audio       sample = floor(t * 16000)
    video       frame  = floor(t * 30000 / 1001)
    IMU         rows with t0 <= ts - start_ts < t1   (IMU has timestamps, and its rate varies)

``Aligner`` loads a segment once and cuts any number of windows from it.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .dataset import AUDIO_RATE, EEG_RATE, VIDEO_FPS, Segment

_EPS = 1e-9


def index_at(t: float, rate: float) -> int:
    """Index of the sample that covers time t (seconds from the segment start)."""
    return int(math.floor(t * rate + _EPS))


def index_range(t0: float, t1: float, rate: float, n: Optional[int] = None) -> slice:
    """Samples covering [t0, t1). The length is round((t1 - t0) * rate) whatever t0 is, so
    equal-length windows always get equal-length arrays. Clipped to [0, n] when n is given."""
    if t1 < t0:
        raise ValueError(f"t1 ({t1}) < t0 ({t0})")
    i0 = index_at(t0, rate)
    i1 = i0 + int(round((t1 - t0) * rate))
    if n is not None:
        i0, i1 = max(0, min(i0, n)), max(0, min(i1, n))
    return slice(i0, i1)


def eeg_slice(t0: float, t1: float, kind: str = "clean", n: Optional[int] = None) -> slice:
    return index_range(t0, t1, EEG_RATE[kind], n)


def audio_slice(t0: float, t1: float, n: Optional[int] = None) -> slice:
    return index_range(t0, t1, AUDIO_RATE, n)


def video_frames(t0: float, t1: float, n: Optional[int] = None) -> range:
    s = index_range(t0, t1, VIDEO_FPS, n)
    return range(s.start, s.stop)


def imu_between(imu: pd.DataFrame, t0: float, t1: float) -> pd.DataFrame:
    """Rows of a table from ``Segment.imu()`` with t0 <= t < t1 (all devices it holds)."""
    t = imu["t"].to_numpy()
    return imu[(t >= t0 - _EPS) & (t < t1 - _EPS)]


def respace(ts, imu_hz: float) -> np.ndarray:
    """One device's sorted timestamps -> one time per sample.

    At ~200 Hz the logger stamps every sample of a Bluetooth batch with the batch's arrival
    time, so consecutive rows share a ``ts``. This spreads each batch evenly up to the next
    batch (the last batch at ``imu_hz``). The output is strictly increasing.
    """
    ts = np.asarray(ts, float)
    out = ts.copy()
    if len(ts) == 0:
        return out
    starts = np.flatnonzero(np.r_[True, np.diff(ts) > 0])
    ends = np.r_[starts[1:], len(ts)]
    for a, b in zip(starts, ends):
        nxt = ts[b] if b < len(ts) else ts[a] + (b - a) / imu_hz
        out[a:b] = ts[a] + (nxt - ts[a]) * np.arange(b - a) / (b - a)
    return out


def sliding_windows(duration: float, length: float, step: float,
                    start: float = 0.0, end: Optional[float] = None) -> List[Tuple[float, float]]:
    """(t0, t1) windows of ``length`` seconds every ``step`` seconds that fit inside
    [start, end] (end defaults to the segment duration)."""
    if length <= 0 or step <= 0:
        raise ValueError("length and step must be positive")
    end = duration if end is None else min(end, duration)
    out = []
    k = 0
    while True:
        t0 = start + k * step
        t1 = t0 + length
        if t1 > end + 1e-6:
            break
        out.append((round(t0, 6), round(t1, 6)))
        k += 1
    return out


class Aligner:
    """Load one segment once, then cut aligned windows from it.

    >>> al = Aligner(seg, eeg="clean", imu=True, audio=True)
    >>> w = al.window(10.0, 12.0)
    >>> w["eeg"].shape, len(w["imu"]), w["audio"].shape, w["video_frames"]
    """

    def __init__(self, seg: Segment, eeg: Optional[str] = "clean", imu: bool = True,
                 audio: bool = False, imu_respaced: bool = False, imu_drop_padded: bool = False,
                 imu_columns: Optional[List[str]] = None):
        self.seg = seg
        self.eeg_kind = eeg
        self.eeg = seg.eeg(eeg) if eeg else None
        self.eeg_rate = EEG_RATE[eeg] if eeg else None
        self.imu = seg.imu(respaced=imu_respaced, drop_padded=imu_drop_padded,
                           columns=imu_columns) if imu else None
        if audio:
            self.audio, self.audio_rate = seg.audio()
        else:
            self.audio, self.audio_rate = None, None
        self._n_frames: Optional[int] = None
        if self.imu is not None:
            # rows are sorted by (device, ts): remember each device's block for fast lookups
            dev = self.imu["device"].to_numpy()
            bounds = np.r_[0, np.flatnonzero(dev[1:] != dev[:-1]) + 1, len(dev)]
            self._imu_t = self.imu["t"].to_numpy()
            self._imu_blocks = list(zip(bounds[:-1], bounds[1:]))

    def imu_window(self, t0: float, t1: float) -> pd.DataFrame:
        """Same rows as ``imu_between(self.imu, t0, t1)``, found by binary search per device."""
        idx = []
        for a, b in self._imu_blocks:
            tt = self._imu_t[a:b]
            i0 = a + np.searchsorted(tt, t0 - _EPS, side="left")
            i1 = a + np.searchsorted(tt, t1 - _EPS, side="left")
            idx.append(np.arange(i0, i1))
        return self.imu.iloc[np.concatenate(idx)] if idx else self.imu.iloc[0:0]

    @property
    def n_video_frames(self) -> Optional[int]:
        if self._n_frames is None and self.seg.has("video/ego.json"):
            self._n_frames = self.seg.video_frame_count()
        return self._n_frames

    def window(self, t0: float, t1: float) -> dict:
        """Everything recorded in [t0, t1) (seconds from the segment start).

        Returns a dict with ``eeg`` [32, n], ``imu`` (DataFrame rows), ``audio`` [n],
        ``video_frames`` (range of ego.mp4 frame indices; nothing is decoded) and
        ``complete`` (False if the window runs past the end of any loaded array).
        """
        out = {"t0": t0, "t1": t1, "complete": True}
        if self.eeg is not None:
            s = eeg_slice(t0, t1, self.eeg_kind, self.eeg.shape[1])
            out["eeg"] = np.asarray(self.eeg[:, s])
            out["eeg_rate"] = self.eeg_rate
            out["complete"] &= (s.stop - s.start) == int(round((t1 - t0) * self.eeg_rate))
        if self.imu is not None:
            out["imu"] = self.imu_window(t0, t1)
        if self.audio is not None:
            s = audio_slice(t0, t1, len(self.audio))
            out["audio"] = self.audio[s]
            out["audio_rate"] = self.audio_rate
            out["complete"] &= (s.stop - s.start) == int(round((t1 - t0) * self.audio_rate))
        out["video_frames"] = video_frames(t0, t1, self.n_video_frames)
        return out
