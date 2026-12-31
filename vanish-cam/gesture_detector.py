"""Detects the 'two fingers to forehead' (teleport) gesture using MediaPipe Tasks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

import config

# MediaPipe hand landmark indices
WRIST = 0
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass
class GestureStatus:
    """Per-frame gesture detection result."""

    pose_matched: bool = False
    near_forehead: bool = False
    gesture_active: bool = False
    hold_progress: float = 0.0
    triggered: bool = False
    on_cooldown: bool = False
    forehead_zone: Optional[Tuple[int, int, int, int]] = None
    fingertip_center: Optional[Tuple[int, int]] = None
    hand_landmarks_px: List[List[Tuple[int, int]]] = field(default_factory=list)


def _dist_2d(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def is_two_fingers_pose(
    landmarks_xy: Sequence[Tuple[float, float]],
    extend_ratio: float = config.FINGER_EXTEND_RATIO,
    curl_ratio: float = config.FINGER_CURL_RATIO,
    max_gap_ratio: float = config.TWO_FINGER_MAX_GAP_RATIO,
) -> bool:
    """Return True if index and middle fingers are straight and held together.

    Uses wrist-relative distance ratios so detection works regardless of hand
    angle (pointing up, tilted sideways toward forehead, etc.) or distance
    from the camera.
    """
    if len(landmarks_xy) < 21:
        return False

    wrist = landmarks_xy[WRIST]
    palm_scale = _dist_2d(wrist, landmarks_xy[MIDDLE_MCP])
    if palm_scale < 1e-6:
        return False

    def ratio(tip_idx: int, pip_idx: int) -> float:
        pip_dist = _dist_2d(wrist, landmarks_xy[pip_idx])
        if pip_dist < 1e-6:
            return 0.0
        return _dist_2d(wrist, landmarks_xy[tip_idx]) / pip_dist

    index_ratio = ratio(INDEX_TIP, INDEX_PIP)
    middle_ratio = ratio(MIDDLE_TIP, MIDDLE_PIP)
    ring_ratio = ratio(RING_TIP, RING_PIP)
    pinky_ratio = ratio(PINKY_TIP, PINKY_PIP)

    index_extended = index_ratio > extend_ratio
    middle_extended = middle_ratio > extend_ratio
    ring_curled = ring_ratio < curl_ratio
    pinky_curled = pinky_ratio < curl_ratio

    # Require index & middle to be clearly more extended than ring & pinky
    distinctly_raised = min(index_ratio, middle_ratio) > max(ring_ratio, pinky_ratio) + 0.06

    tip_gap = _dist_2d(landmarks_xy[INDEX_TIP], landmarks_xy[MIDDLE_TIP])
    fingers_together = (tip_gap / palm_scale) <= max_gap_ratio

    return (
        index_extended
        and middle_extended
        and ring_curled
        and pinky_curled
        and distinctly_raised
        and fingers_together
    )


def compute_forehead_zone(
    face_box: Tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
    eye_y: Optional[float] = None,
) -> Tuple[int, int, int, int]:
    """Compute a generous forehead hit-zone (x1, y1, x2, y2) in pixel coordinates."""
    fx, fy, fw, fh = face_box
    x1 = int(max(0, fx - 0.12 * fw))
    x2 = int(min(frame_w - 1, fx + 1.12 * fw))
    # Extend slightly above the detected box top because BlazeFace starts near eyebrows
    y1 = int(max(0, fy - 0.30 * fh))
    if eye_y is not None:
        y2 = int(min(frame_h - 1, eye_y + 0.10 * fh))
    else:
        y2 = int(min(frame_h - 1, fy + 0.42 * fh))

    if y2 <= y1:
        y2 = min(frame_h - 1, y1 + max(10, int(0.25 * fh)))
    return (x1, y1, x2, y2)


def point_in_zone(
    point: Tuple[int, int], zone: Tuple[int, int, int, int]
) -> bool:
    px, py = point
    x1, y1, x2, y2 = zone
    return x1 <= px <= x2 and y1 <= py <= y2


class GestureHoldTracker:
    """Tracks continuous gesture hold duration with release grace and cooldown."""

    def __init__(
        self,
        hold_seconds: float = config.GESTURE_HOLD_SECONDS,
        cooldown_seconds: float = config.GESTURE_COOLDOWN_SECONDS,
        release_grace_seconds: float = config.GESTURE_RELEASE_GRACE_SECONDS,
    ) -> None:
        self.hold_seconds = max(0.05, float(hold_seconds))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.release_grace_seconds = max(0.0, float(release_grace_seconds))

        self._hold_start: Optional[float] = None
        self._last_active: Optional[float] = None
        self._cooldown_until: float = 0.0

    def reset(self) -> None:
        self._hold_start = None
        self._last_active = None

    def update(self, active: bool, now: float) -> Tuple[float, bool, bool]:
        """Advance hold timer.

        Returns:
            (hold_progress [0..1], triggered, on_cooldown)
        """
        on_cooldown = now < self._cooldown_until
        if on_cooldown:
            self.reset()
            return 0.0, False, True

        if active:
            if self._hold_start is None:
                self._hold_start = now
            self._last_active = now
        elif self._hold_start is not None and self._last_active is not None:
            if (now - self._last_active) > self.release_grace_seconds:
                self.reset()
                return 0.0, False, False
        else:
            return 0.0, False, False

        elapsed = now - self._hold_start
        progress = min(1.0, max(0.0, elapsed / self.hold_seconds))
        if elapsed >= self.hold_seconds:
            self.reset()
            self._cooldown_until = now + self.cooldown_seconds
            return 1.0, True, False

        return progress, False, False


class ForeheadGestureDetector:
    """MediaPipe Tasks detector for the two-fingers-to-forehead teleport gesture."""

    def __init__(
        self,
        hand_model_path: Path,
        face_model_path: Path,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp

        hand_options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(hand_model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=config.MIN_HAND_CONFIDENCE,
            min_hand_presence_confidence=config.MIN_HAND_CONFIDENCE,
            min_tracking_confidence=config.MIN_HAND_CONFIDENCE,
        )
        face_options = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(face_model_path)),
            running_mode=vision.RunningMode.VIDEO,
            min_detection_confidence=config.MIN_FACE_CONFIDENCE,
        )

        self._hand_landmarker = vision.HandLandmarker.create_from_options(hand_options)
        self._face_detector = vision.FaceDetector.create_from_options(face_options)
        self._tracker = GestureHoldTracker()

        self._last_forehead_zone: Optional[Tuple[int, int, int, int]] = None
        self._last_face_time: float = -1e9
        self._last_timestamp_ms: int = -1

    def _next_timestamp_ms(self, now: float) -> int:
        ts = int(now * 1000.0)
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts
        return ts

    def detect(self, bgr_frame: np.ndarray, now: float) -> GestureStatus:
        """Analyze raw webcam BGR frame and return gesture status."""
        h, w = bgr_frame.shape[:2]
        rgb = np.ascontiguousarray(bgr_frame[:, :, ::-1])
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts_ms = self._next_timestamp_ms(now)

        # 1. Face detection (for forehead zone), cached briefly when occluded by hand
        face_result = self._face_detector.detect_for_video(mp_image, ts_ms)
        forehead_zone: Optional[Tuple[int, int, int, int]] = None
        if face_result.detections:
            # Pick the largest detected face (closest person)
            best = max(
                face_result.detections,
                key=lambda d: d.bounding_box.width * d.bounding_box.height,
            )
            bb = best.bounding_box
            eye_y: Optional[float] = None
            if best.keypoints and len(best.keypoints) >= 2:
                eye_y = ((best.keypoints[0].y + best.keypoints[1].y) * 0.5) * h
            forehead_zone = compute_forehead_zone(
                (bb.origin_x, bb.origin_y, bb.width, bb.height),
                frame_w=w,
                frame_h=h,
                eye_y=eye_y,
            )
            self._last_forehead_zone = forehead_zone
            self._last_face_time = now
        elif (
            self._last_forehead_zone is not None
            and (now - self._last_face_time) <= config.FACE_CACHE_SECONDS
        ):
            forehead_zone = self._last_forehead_zone

        # 2. Hand landmark detection
        hand_result = self._hand_landmarker.detect_for_video(mp_image, ts_ms)
        pose_matched = False
        near_forehead = False
        fingertip_center: Optional[Tuple[int, int]] = None
        all_landmarks_px: List[List[Tuple[int, int]]] = []

        if hand_result.hand_landmarks:
            for hand_lms in hand_result.hand_landmarks:
                # Aspect-corrected coordinates for accurate distance ratios
                pts_norm_aspect = [(lm.x * w, lm.y * h) for lm in hand_lms]
                pts_px = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
                all_landmarks_px.append(pts_px)

                if is_two_fingers_pose(pts_norm_aspect):
                    pose_matched = True
                    idx_tip = pts_px[INDEX_TIP]
                    mid_tip = pts_px[MIDDLE_TIP]
                    center = ((idx_tip[0] + mid_tip[0]) // 2, (idx_tip[1] + mid_tip[1]) // 2)
                    fingertip_center = center
                    if forehead_zone is not None and point_in_zone(center, forehead_zone):
                        near_forehead = True
                        break

        gesture_active = pose_matched and near_forehead
        hold_progress, triggered, on_cooldown = self._tracker.update(gesture_active, now)

        return GestureStatus(
            pose_matched=pose_matched,
            near_forehead=near_forehead,
            gesture_active=gesture_active,
            hold_progress=hold_progress,
            triggered=triggered,
            on_cooldown=on_cooldown,
            forehead_zone=forehead_zone,
            fingertip_center=fingertip_center,
            hand_landmarks_px=all_landmarks_px,
        )

    def reset_tracker(self) -> None:
        self._tracker.reset()

    def close(self) -> None:
        self._hand_landmarker.close()
        self._face_detector.close()
