"""Onset detector: finds sudden loud sounds and cuts a clip around them."""
from collections import deque

import numpy as np

PRE_BLOCKS = 10
POST_BLOCKS = 40
MIN_PEAK = 0.15
RATIO = 8.0
REFRACTORY_BLOCKS = 15


class OnsetDetector:
    def __init__(self, min_peak=MIN_PEAK, ratio=RATIO):
        self.min_peak = min_peak
        self.ratio = ratio
        self.floor = 0.01
        self.history = deque(maxlen=PRE_BLOCKS)
        self.pending = []
        self.wait = 0
        self.armed = True

    @property
    def threshold(self):
        return max(self.min_peak, self.floor * self.ratio)

    def process(self, block):
        """Take one block. Return a list of finished clips (often empty)."""
        peak = float(np.max(np.abs(block)))
        threshold = self.threshold
        self.wait = max(0, self.wait - 1)

        if peak < threshold / 2:
            self.armed = True

        if peak >= threshold and self.armed and self.wait == 0:
            silence = [np.zeros_like(block)] * (PRE_BLOCKS - len(self.history))
            self.pending.append(silence + list(self.history))
            self.wait = REFRACTORY_BLOCKS
            self.armed = False
        elif peak < threshold:
            self.floor = 0.99 * self.floor + 0.01 * peak

        self.history.append(block)

        finished = []
        still_recording = []
        for clip in self.pending:
            clip.append(block)
            if len(clip) == PRE_BLOCKS + POST_BLOCKS:
                finished.append(np.concatenate(clip))
            else:
                still_recording.append(clip)
        self.pending = still_recording
        return finished
