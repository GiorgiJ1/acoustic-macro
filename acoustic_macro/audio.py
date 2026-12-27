"""Microphone capture: gives the program small blocks of sound."""
import queue

import sounddevice as sd

SAMPLE_RATE = 16_000
BLOCK_SIZE = 160


class Microphone:
    def __init__(self, device=None):
        self.device = device
        self.blocks = queue.Queue(maxsize=500)
        self.lost = 0
        self.stream = None

    def _callback(self, indata, frames, time, status):
        if status.input_overflow:
            self.lost += 1
        try:
            self.blocks.put_nowait(indata[:, 0].copy())
        except queue.Full:
            self.lost += 1

    def __enter__(self):
        self.stream = sd.InputStream(
            device=self.device,
            channels=1,
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            dtype="float32",
            callback=self._callback,
        )
        self.stream.start()
        return self

    def __exit__(self, *exc):
        self.stream.stop()
        self.stream.close()

    def read(self):
        """Wait for the next block."""
        return self.blocks.get(timeout=2)
