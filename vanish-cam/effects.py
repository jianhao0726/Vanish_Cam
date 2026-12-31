"""Smooth fade/dissolve effect and visibility state machine."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

import config


def ease_in_out_cubic(t: float) -> float:
    """Smooth S-curve easing mapped from [0, 1] -> [0, 1]."""
    t = min(1.0, max(0.0, float(t)))
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def refine_person_mask(
    raw_mask: np.ndarray,
    prev_mask: Optional[np.ndarray] = None,
    ema_alpha: float = config.MASK_EMA_ALPHA,
    feather_ksize: int = config.MASK_FEATHER_KSIZE,
    low: float = config.MASK_THRESHOLD_LOW,
    high: float = config.MASK_THRESHOLD_HIGH,
) -> np.ndarray:
    """Remap, temporally smooth, and feather a person confidence mask."""
    mask = np.clip(raw_mask.astype(np.float32), 0.0, 1.0)

    # Contrast ramp: suppress faint background noise and solidify torso/face
    denom = max(1e-4, high - low)
    mask = np.clip((mask - low) / denom, 0.0, 1.0)

    # Temporal smoothing reduces edge shimmer
    if prev_mask is not None and prev_mask.shape == mask.shape:
        a = min(1.0, max(0.05, float(ema_alpha)))
        mask = a * mask + (1.0 - a) * prev_mask

    # Gentle Gaussian feathering for a natural dissolve border
    k = int(feather_ksize)
    if k > 1:
        if k % 2 == 0:
            k += 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)

    return np.clip(mask, 0.0, 1.0)


def blend_fade_frame(
    live_frame: np.ndarray,
    background_frame: np.ndarray,
    person_mask: np.ndarray,
    visibility: float,
    full_background_when_vanished: bool = config.FULL_BACKGROUND_BLEND,
) -> np.ndarray:
    """Blend live webcam frame with empty background using person mask & visibility."""
    vis = min(1.0, max(0.0, float(visibility)))

    if vis >= 0.999:
        return live_frame
    if vis <= 0.001 and full_background_when_vanished:
        return background_frame.copy()

    alpha = (person_mask * vis)[..., np.newaxis]
    blended = (
        live_frame.astype(np.float32) * alpha
        + background_frame.astype(np.float32) * (1.0 - alpha)
    )
    return np.clip(blended, 0, 255).astype(np.uint8)


class VanishStateMachine:
    """Manages smooth transitions between visible and vanished states."""

    def __init__(
        self,
        vanish_duration: float = config.VANISH_DURATION_SECONDS,
        appear_duration: float = config.APPEAR_DURATION_SECONDS,
    ) -> None:
        self.vanish_duration = max(0.05, float(vanish_duration))
        self.appear_duration = max(0.05, float(appear_duration))

        self.state: str = "visible"  # "visible" | "vanishing" | "vanished" | "appearing"
        self.visibility: float = 1.0  # linear 1.0 (visible) .. 0.0 (vanished)
        self._last_time: Optional[float] = None

    @property
    def is_vanished_or_vanishing(self) -> bool:
        return self.state in ("vanished", "vanishing")

    def toggle(self, now: float) -> None:
        """Toggle target visibility smoothly, even mid-transition."""
        self.update(now)
        if self.state in ("visible", "appearing"):
            self.state = "vanishing"
        else:
            self.state = "appearing"

    def force_visible(self) -> None:
        """Immediately reset to fully visible."""
        self.state = "visible"
        self.visibility = 1.0
        self._last_time = None

    def update(self, now: float) -> Tuple[str, float, float]:
        """Advance transition and return (state, linear_visibility, eased_visibility)."""
        if self._last_time is None:
            self._last_time = now
            return self.state, self.visibility, ease_in_out_cubic(self.visibility)

        dt = max(0.0, now - self._last_time)
        self._last_time = now

        if self.state == "vanishing":
            self.visibility = max(0.0, self.visibility - dt / self.vanish_duration)
            if self.visibility <= 0.0:
                self.state = "vanished"
        elif self.state == "appearing":
            self.visibility = min(1.0, self.visibility + dt / self.appear_duration)
            if self.visibility >= 1.0:
                self.state = "visible"

        return self.state, self.visibility, ease_in_out_cubic(self.visibility)


class SmoothFadeEffect:
    """Applies real-time person segmentation and smooth fade/dissolve blending."""

    def __init__(self, segmenter_model_path: Path) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(segmenter_model_path)
            ),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self._prev_mask: Optional[np.ndarray] = None
        self._last_timestamp_ms: int = -1

    def _next_timestamp_ms(self, now: float) -> int:
        ts = int(now * 1000.0)
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts
        return ts

    def _extract_person_mask(self, bgr_frame: np.ndarray, now: float) -> np.ndarray:
        h, w = bgr_frame.shape[:2]
        rgb = np.ascontiguousarray(bgr_frame[:, :, ::-1])
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._segmenter.segment_for_video(mp_image, self._next_timestamp_ms(now))

        if not result.confidence_masks:
            return np.zeros((h, w), dtype=np.float32)

        # Single-output selfie_segmenter uses index 0 for person; multi-output uses index 1
        masks = result.confidence_masks
        person_view = masks[1].numpy_view() if len(masks) >= 2 else masks[0].numpy_view()
        raw = np.squeeze(person_view).astype(np.float32)
        if raw.shape[:2] != (h, w):
            raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)

        refined = refine_person_mask(raw, prev_mask=self._prev_mask)
        self._prev_mask = refined
        return refined

    def reset_mask(self) -> None:
        self._prev_mask = None

    def apply(
        self,
        live_frame: np.ndarray,
        background_frame: Optional[np.ndarray],
        eased_visibility: float,
        now: float,
    ) -> np.ndarray:
        """Return composited frame with smooth fade dissolve."""
        if background_frame is None or eased_visibility >= 0.999:
            return live_frame

        if eased_visibility <= 0.001 and config.FULL_BACKGROUND_BLEND:
            return background_frame.copy()

        mask = self._extract_person_mask(live_frame, now)
        return blend_fade_frame(
            live_frame=live_frame,
            background_frame=background_frame,
            person_mask=mask,
            visibility=eased_visibility,
        )

    def close(self) -> None:
        self._segmenter.close()
