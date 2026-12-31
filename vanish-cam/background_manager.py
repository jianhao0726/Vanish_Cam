"""Background snapshot management with countdown and median denoising."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

import config


class BackgroundManager:
    """Captures a clean static background frame using multi-frame median averaging."""

    def __init__(
        self,
        countdown_seconds: float = config.BG_COUNTDOWN_SECONDS,
        capture_frames: int = config.BG_CAPTURE_FRAMES,
    ) -> None:
        self.countdown_seconds = max(0.0, float(countdown_seconds))
        self.capture_frames = max(1, int(capture_frames))

        self.background: Optional[np.ndarray] = None
        self._state: str = "idle"  # "idle" | "countdown" | "capturing"
        self._countdown_start: float = 0.0
        self._samples: List[np.ndarray] = []

    @property
    def has_background(self) -> bool:
        return self.background is not None

    @property
    def is_busy(self) -> bool:
        return self._state != "idle"

    def start_capture(self, now: float, skip_countdown: bool = False) -> None:
        """Begin capturing a fresh empty-room background."""
        self._samples.clear()
        if skip_countdown or self.countdown_seconds <= 0.0:
            self._state = "capturing"
        else:
            self._state = "countdown"
            self._countdown_start = now

    def cancel(self) -> None:
        self._samples.clear()
        self._state = "idle"

    def update(self, frame: np.ndarray, now: float) -> Tuple[str, float]:
        """Advance capture state for the current frame.

        Returns:
            (status, value) where status is one of:
            - "idle": not capturing
            - "countdown": value is seconds remaining
            - "capturing": value is progress in [0.0, 1.0]
            - "done": capture finished on this frame (value = 1.0)
        """
        if self._state == "idle":
            return "idle", 0.0

        if self._state == "countdown":
            elapsed = now - self._countdown_start
            remaining = self.countdown_seconds - elapsed
            if remaining > 0.0:
                return "countdown", remaining
            self._state = "capturing"

        # Collecting frames
        self._samples.append(frame.copy())
        progress = min(1.0, len(self._samples) / self.capture_frames)

        if len(self._samples) >= self.capture_frames:
            stack = np.stack(self._samples, axis=0)
            self.background = np.median(stack, axis=0).astype(np.uint8)
            self._samples.clear()
            self._state = "idle"
            return "done", 1.0

        return "capturing", progress

    def get_background(self, shape: Tuple[int, int, int]) -> Optional[np.ndarray]:
        """Return background image resized to match the current frame shape if needed."""
        if self.background is None:
            return None
        if self.background.shape == shape:
            return self.background
        import cv2

        h, w = shape[:2]
        return cv2.resize(self.background, (w, h), interpolation=cv2.INTER_LINEAR)
