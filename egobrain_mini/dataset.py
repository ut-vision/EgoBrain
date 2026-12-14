"""Read a local copy of EgoBrain-Mini (the Hugging Face layout).

    <root>/P0001/manifest.json
    <root>/P0001/segments/phase2/<segment_id>/meta.json
                                             eeg/raw.npy     [32, T] float32, uV, 256 Hz
                                             eeg/clean.npy   [32, T] float32, standardized, 200 Hz
                                             imu/imu.parquet long format, one row per sample and device
                                             audio/ego.wav   16 kHz mono PCM16
                                             video/ego.mp4   854x480, 30000/1001 fps
                                             video/ego.json  source chapter + frame range
                                             video/redaction_windows.json  (only where needed)

Nothing is loaded until it is asked for, so a partial download (for example without the
videos) works for everything that does not need the missing files.
"""
from __future__ import annotations

import glob
import json
import os
import re
import wave
from typing import Dict, Iterable, Iterator, List, Optional

import numpy as np
import pandas as pd

EEG_RATE = {"raw": 256.0, "clean": 200.0}
AUDIO_RATE = 16000
VIDEO_FPS = 30000 / 1001
IMU_DEVICES = ("imu_1", "imu_2", "imu_3", "imu_4")
IMU_PLACEMENT = {
    "imu_1": "left wrist",
    "imu_2": "left upper arm",
    "imu_3": "right wrist",
    "imu_4": "right upper arm",
}
LABEL_KEYS = ("action", "action_class", "verb", "verb_class", "noun", "noun_class")
_SUBJECT_RE = re.compile(r"P\d{4}$")


class Segment:
    """One sub-action: every modality cut to the same [start_ts, end_ts].

    Times used by this package are seconds from the segment start (t = 0 at ``start_ts``),
    unless a name says ``ts`` (Unix seconds, as stored in ``meta.json`` and ``imu.parquet``).
    """

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.segment_id = os.path.basename(self.path.rstrip(os.sep))
        self._meta: Optional[dict] = None

    def __repr__(self) -> str:
        return f"Segment({self.segment_id!r})"

    # ---------------------------------------------------------------- metadata
    @property
    def meta(self) -> dict:
        if self._meta is None:
            with open(self._file("meta.json"), encoding="utf-8") as f:
                self._meta = json.load(f)
        return self._meta

    @property
    def subject_id(self) -> str:
        return self.meta["subject_id"]

    @property
    def start_ts(self) -> float:
        return float(self.meta["start_ts"])

    @property
    def end_ts(self) -> float:
        return float(self.meta["end_ts"])

    @property
    def duration(self) -> float:
        return float(self.meta["duration_sec"])

    @property
    def is_task(self) -> bool:
        """False for the two calibration segments of each subject (category 'auxiliary')."""
        return self.meta.get("category") == "task"

    @property
    def label(self) -> Optional[dict]:
        """verb / noun / action and their class ids; None for calibration segments."""
        if "action_class" not in self.meta:
            return None
        return {k: self.meta[k] for k in LABEL_KEYS if k in self.meta}

    def _file(self, rel: str) -> str:
        return os.path.join(self.path, rel)

    def has(self, rel: str) -> bool:
        """True if the file is present locally, e.g. ``seg.has('video/ego.mp4')``."""
        return os.path.exists(self._file(rel))

    # ---------------------------------------------------------------- EEG
    def eeg(self, kind: str = "clean", mmap: bool = True) -> np.ndarray:
        """[32, T] float32. kind='clean' (200 Hz) or 'raw' (256 Hz, microvolts).

        With mmap=True only the parts you index are read from disk.
        """
        if kind not in EEG_RATE:
            raise ValueError(f"kind must be one of {sorted(EEG_RATE)}, got {kind!r}")
        return np.load(self._file(f"eeg/{kind}.npy"), mmap_mode="r" if mmap else None)

    def eeg_shape(self, kind: str = "clean") -> tuple:
        """Shape from the .npy header only (no data read)."""
        return tuple(self.eeg(kind, mmap=True).shape)

    # ---------------------------------------------------------------- IMU
    def imu(self, devices: Optional[Iterable[str]] = None, drop_padded: bool = False,
            respaced: bool = False, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Long-format IMU table with an added column ``t`` (seconds from the segment start).

        devices      subset of imu_1..imu_4 (see IMU_PLACEMENT); default all four.
        drop_padded  drop rows with ``is_padded`` (filled in at the segment edges, not recorded).
        respaced     spread each batch of equal timestamps evenly up to the next batch, per
                     device (see ``align.respace``); ``t`` is then strictly increasing per device.
        columns      read only these sensor columns (``device``, ``ts``, ``is_padded`` are always read).
        """
        cols = None
        if columns is not None:
            cols = list(dict.fromkeys(["device", "ts", "is_padded"] + list(columns)))
        df = pd.read_parquet(self._file("imu/imu.parquet"), columns=cols)
        if devices is not None:
            devices = list(devices)
            unknown = set(devices) - set(IMU_DEVICES)
            if unknown:
                raise ValueError(f"unknown IMU device(s) {sorted(unknown)}; use {IMU_DEVICES}")
            df = df[df["device"].isin(devices)]
        if drop_padded and "is_padded" in df:
            df = df[~df["is_padded"]]
        df = df.sort_values(["device", "ts"], kind="stable").reset_index(drop=True)
        if respaced:
            from .align import respace
            parts = []
            for dev, g in df.groupby("device", sort=True):
                g = g.copy()
                g["ts"] = respace(g["ts"].to_numpy(), self.imu_rate(dev))
                parts.append(g)
            df = pd.concat(parts, ignore_index=True) if parts else df
        df["t"] = df["ts"] - self.start_ts
        return df

    def imu_rate(self, device: Optional[str] = None) -> float:
        """Measured rate from meta.json: per device if given (falls back to the segment mean)."""
        if device is not None:
            per = self.meta.get("imu_hz_per_device") or {}
            if per.get(device):
                return float(per[device])
        return float(self.meta["imu_hz"])

    # ---------------------------------------------------------------- audio
    def audio(self) -> tuple:
        """(samples float32 in [-1, 1], rate). Mono 16 kHz."""
        with wave.open(self._file("audio/ego.wav"), "rb") as w:
            rate, n, width, ch = w.getframerate(), w.getnframes(), w.getsampwidth(), w.getnchannels()
            if width != 2 or ch != 1:
                raise ValueError(f"expected mono PCM16, got {ch} channel(s) x {8 * width} bit")
            x = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
        return x, rate

    def audio_frames(self) -> int:
        """Sample count from the WAV header only."""
        with wave.open(self._file("audio/ego.wav"), "rb") as w:
            return w.getnframes()

    # ---------------------------------------------------------------- video
    @property
    def video_path(self) -> str:
        return self._file("video/ego.mp4")

    def video_frame_count(self) -> int:
        """Frame count of ego.mp4, from video/ego.json (no video decoding)."""
        with open(self._file("video/ego.json"), encoding="utf-8") as f:
            parts = json.load(f)
        return int(sum(p["end_frame"] - p["start_frame"] for p in parts))

    def read_frames(self, frame_indices: Iterable[int]) -> Dict[int, np.ndarray]:
        """Decode the requested frames of ego.mp4 (RGB, HxWx3 uint8). Needs opencv-python."""
        import cv2  # optional dependency
        wanted = sorted(set(int(i) for i in frame_indices))
        out: Dict[int, np.ndarray] = {}
        cap = cv2.VideoCapture(self.video_path)
        try:
            for i in wanted:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, frame = cap.read()
                if ok:
                    out[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
        return out

    # ---------------------------------------------------------------- annotations
    def redaction_windows(self) -> List[dict]:
        """Contents of video/redaction_windows.json ([] when the segment has none)."""
        p = self._file("video/redaction_windows.json")
        if not os.path.exists(p):
            return []
        with open(p, encoding="utf-8") as f:
            return json.load(f)


class MiniDataset:
    """Index of a local EgoBrain-Mini copy.

    >>> ds = MiniDataset("/data/EgoBrain-Mini")
    >>> ds.index.head()                      # one row per segment
    >>> seg = ds.segment("P0001_phase2_022_drink-water-b")
    """

    def __init__(self, root: str):
        self.root = os.path.abspath(os.path.expanduser(root))
        if not os.path.isdir(self.root):
            raise FileNotFoundError(f"EgoBrain-Mini root not found: {self.root}")
        self._index: Optional[pd.DataFrame] = None

    @property
    def index(self) -> pd.DataFrame:
        if self._index is None:
            self._index = self._build_index()
        return self._index

    def _build_index(self) -> pd.DataFrame:
        rows = []
        subjects = sorted(d for d in os.listdir(self.root)
                          if _SUBJECT_RE.match(d) and os.path.isdir(os.path.join(self.root, d)))
        for subj in subjects:
            seg_root = os.path.join(self.root, subj, "segments", "phase2")
            man = os.path.join(self.root, subj, "manifest.json")
            if os.path.exists(man):
                with open(man, encoding="utf-8") as f:
                    entries = json.load(f)["segments"]
            else:
                entries = []
                for p in sorted(glob.glob(os.path.join(seg_root, "*", "meta.json"))):
                    with open(p, encoding="utf-8") as f:
                        entries.append(json.load(f))
            for e in entries:
                path = os.path.join(seg_root, e["segment_id"])
                if not os.path.isdir(path):
                    continue  # not downloaded
                rows.append({
                    "segment_id": e["segment_id"],
                    "subject_id": e["subject_id"],
                    "sequence": int(e["sequence"]),
                    "category": e["category"],
                    "action": e.get("action"),
                    "action_class": int(e["action_class"]) if "action_class" in e else -1,
                    "verb": e.get("verb"),
                    "verb_class": int(e["verb_class"]) if "verb_class" in e else -1,
                    "noun": e.get("noun"),
                    "noun_class": int(e["noun_class"]) if "noun_class" in e else -1,
                    "start_ts": float(e["start_ts"]),
                    "end_ts": float(e["end_ts"]),
                    "duration_sec": float(e["duration_sec"]),
                    "path": path,
                })
        if not rows:
            raise RuntimeError(
                f"No segments found under {self.root}. Expected "
                f"<root>/P0001/segments/phase2/<segment_id>/meta.json (the Hugging Face layout).")
        df = pd.DataFrame(rows)
        return df.sort_values(["subject_id", "sequence", "segment_id"], kind="stable").reset_index(drop=True)

    def subjects(self) -> List[str]:
        return sorted(self.index["subject_id"].unique())

    def segment(self, segment_id: str) -> Segment:
        hit = self.index[self.index["segment_id"] == segment_id]
        if hit.empty:
            raise KeyError(segment_id)
        return Segment(hit["path"].iloc[0])

    def segments(self, subjects: Optional[Iterable[str]] = None, tasks_only: bool = True) -> List[Segment]:
        """Segments in index order; by default without the calibration segments."""
        df = self.index
        if subjects is not None:
            df = df[df["subject_id"].isin(list(subjects))]
        if tasks_only:
            df = df[df["category"] == "task"]
        return [Segment(p) for p in df["path"]]

    def __len__(self) -> int:
        return len(self.index)

    def __iter__(self) -> Iterator[Segment]:
        return iter(Segment(p) for p in self.index["path"])
