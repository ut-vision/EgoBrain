"""Official toolkit for the EgoBrain dataset.

Load EgoBrain-Mini, align EEG / IMU / audio / video in time, filter known data issues, and use
the subject-level splits.
"""
from . import align, quality, split
from .align import Aligner, respace, sliding_windows
from .dataset import (AUDIO_RATE, EEG_RATE, IMU_DEVICES, IMU_PLACEMENT, VIDEO_FPS, MiniDataset,
                      Segment)

__version__ = "0.1.0"

__all__ = [
    "MiniDataset", "Segment", "Aligner", "respace", "sliding_windows",
    "EEG_RATE", "AUDIO_RATE", "VIDEO_FPS", "IMU_DEVICES", "IMU_PLACEMENT",
    "align", "quality", "split",
]
