"""VanishCam - Live webcam where two fingers to your forehead smoothly fades you away and back."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Tuple

import cv2
import numpy as np

import config
from background_manager import BackgroundManager
from effects import SmoothFadeEffect, VanishStateMachine
from gesture_detector import (
    HAND_CONNECTIONS,
    ForeheadGestureDetector,
    GestureStatus,
)
from model_manager import ensure_models


def draw_text_with_shadow(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    scale: float = 0.65,
    color: Tuple[int, int, int] = config.COLOR_TEXT,
    thickness: int = 2,
) -> None:
    cv2.putText(
        img, text, (org[0] + 1, org[1] + 1),
        cv2.FONT_HERSHEY_SIMPLEX, scale, config.COLOR_SHADOW, thickness + 2, cv2.LINE_AA,
    )
    cv2.putText(
        img, text, org,
        cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA,
    )


def draw_pill_banner(
    img: np.ndarray,
    text: str,
    center_y: int,
    bg_color: Tuple[int, int, int] = (20, 20, 24),
    text_color: Tuple[int, int, int] = config.COLOR_TEXT,
    scale: float = 0.68,
) -> None:
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
    pad_x, pad_y = 20, 12
    x1 = max(10, (w - tw) // 2 - pad_x)
    x2 = min(w - 10, (w + tw) // 2 + pad_x)
    y1 = max(10, center_y - th // 2 - pad_y)
    y2 = min(h - 10, center_y + th // 2 + pad_y)

    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
    cv2.addWeighted(overlay, 0.68, img, 0.32, 0, img)
    cv2.rectangle(img, (x1, y1), (x2, y2), (75, 75, 85), 1, cv2.LINE_AA)
    cv2.putText(
        img, text, ((w - tw) // 2, y1 + pad_y + th - 2),
        font, scale, text_color, 2, cv2.LINE_AA,
    )


def draw_hold_ring(
    img: np.ndarray,
    center: Tuple[int, int],
    progress: float,
    radius: int = 34,
) -> None:
    if progress <= 0.0:
        return
    # Dark backing ring
    cv2.circle(img, center, radius, (20, 20, 24), 7, cv2.LINE_AA)
    # Progress arc
    end_angle = int(-90 + 360 * min(1.0, progress))
    cv2.ellipse(
        img,
        center,
        (radius, radius),
        0,
        -90,
        end_angle,
        config.COLOR_ACCENT,
        5,
        cv2.LINE_AA,
    )


def draw_debug_overlay(img: np.ndarray, status: GestureStatus) -> None:
    if status.forehead_zone is not None:
        x1, y1, x2, y2 = status.forehead_zone
        zone_color = (80, 240, 120) if status.near_forehead else (255, 190, 60)
        cv2.rectangle(img, (x1, y1), (x2, y2), zone_color, 2, cv2.LINE_AA)
        draw_text_with_shadow(img, "forehead zone", (x1, max(20, y1 - 8)), 0.48, zone_color, 1)

    for pts in status.hand_landmarks_px:
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, pts[a], pts[b], (220, 220, 220), 1, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(img, pt, 3, (90, 220, 255), -1, cv2.LINE_AA)

    if status.fingertip_center is not None:
        tip_color = (80, 255, 120) if status.near_forehead else (0, 215, 255)
        cv2.circle(img, status.fingertip_center, 8, tip_color, -1, cv2.LINE_AA)


def draw_hud(
    img: np.ndarray,
    state: str,
    bg_status: str,
    bg_value: float,
    has_background: bool,
    gesture_status: GestureStatus,
    fps: float,
    show_hud: bool,
) -> None:
    h, w = img.shape[:2]

    # Always show countdown/capture progress so user knows when to step back in
    if bg_status == "countdown":
        secs = max(1, int(np.ceil(bg_value)))
        draw_pill_banner(img, f"Step out of frame... {secs}", h // 2, text_color=config.COLOR_ACCENT, scale=1.0)
        return
    if bg_status == "capturing":
        pct = int(bg_value * 100)
        draw_pill_banner(img, f"Capturing empty background... {pct}%", h // 2, text_color=config.COLOR_ACCENT, scale=0.85)
        return

    # Always draw gesture hold ring when actively holding (feedback even in minimal mode)
    if gesture_status.hold_progress > 0.0:
        ring_center = gesture_status.fingertip_center
        if ring_center is None and gesture_status.forehead_zone is not None:
            x1, y1, x2, y2 = gesture_status.forehead_zone
            ring_center = ((x1 + x2) // 2, (y1 + y2) // 2)
        if ring_center is None:
            ring_center = (w // 2, h // 4)
        draw_hold_ring(img, ring_center, gesture_status.hold_progress)

    if not show_hud:
        return

    # Top-left status badge
    if not has_background:
        badge_text = "NO BACKGROUND"
        badge_color = (90, 190, 255)
        draw_pill_banner(
            img,
            "Press SPACE and step out to capture your empty background",
            h - 62,
            text_color=config.COLOR_ACCENT,
            scale=0.62,
        )
    elif state == "vanished":
        badge_text = "VANISHED"
        badge_color = config.COLOR_VANISHED
    elif state == "vanishing":
        badge_text = "VANISHING..."
        badge_color = config.COLOR_VANISHED
    elif state == "appearing":
        badge_text = "APPEARING..."
        badge_color = config.COLOR_VISIBLE
    else:
        badge_text = "VISIBLE"
        badge_color = config.COLOR_VISIBLE

    cv2.circle(img, (28, 30), 7, badge_color, -1, cv2.LINE_AA)
    draw_text_with_shadow(img, badge_text, (44, 37), 0.65, badge_color, 2)

    # Top-right subtle FPS readout
    fps_text = f"{fps:4.1f} FPS"
    draw_text_with_shadow(img, fps_text, (w - 115, 35), 0.52, (200, 200, 200), 1)

    # Bottom control legend
    legend = (
        "2 fingers to forehead: vanish / reappear  |  "
        "SPACE: capture bg  |  V: toggle  |  R: reset  |  D: debug  |  H: HUD  |  F: fullscreen  |  Q: quit"
    )
    draw_text_with_shadow(img, legend, (18, h - 18), 0.44, (220, 220, 220), 1)


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam index {index}. "
            "Check that no other app is using it or try --camera 1."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VanishCam - smooth gesture-triggered vanish webcam.")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="Webcam device index.")
    parser.add_argument("--width", type=int, default=config.FRAME_WIDTH, help="Requested capture width.")
    parser.add_argument("--height", type=int, default=config.FRAME_HEIGHT, help="Requested capture height.")
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirror flip.")
    parser.add_argument("--debug", action="store_true", help="Start with gesture debug overlay enabled.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    print("[VanishCam] Preparing MediaPipe models...")
    model_paths = ensure_models()

    print("[VanishCam] Initializing camera and vision pipeline...")
    cap = open_camera(args.camera, args.width, args.height)
    detector = ForeheadGestureDetector(
        hand_model_path=model_paths["hand_landmarker.task"],
        face_model_path=model_paths["blaze_face_short_range.tflite"],
    )
    fade_effect = SmoothFadeEffect(
        segmenter_model_path=model_paths["selfie_segmenter_landscape.tflite"],
    )
    bg_manager = BackgroundManager()
    state_machine = VanishStateMachine()

    mirror = config.MIRROR_CAMERA and not args.no_mirror
    show_hud = config.SHOW_HUD_DEFAULT
    show_debug = config.SHOW_DEBUG_DEFAULT or args.debug
    fullscreen = False
    capture_flash_until = 0.0

    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
    prev_frame_time = time.monotonic()
    fps = 0.0

    print("[VanishCam] Ready! Press SPACE to capture your empty background, or Q to quit.")
    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                time.sleep(0.01)
                continue

            now = time.monotonic()
            dt = max(1e-6, now - prev_frame_time)
            prev_frame_time = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0.0 else (1.0 / dt)

            if mirror:
                raw_frame = cv2.flip(raw_frame, 1)

            # Update background capture workflow if active
            bg_status, bg_value = bg_manager.update(raw_frame, now)
            if bg_status == "done":
                fade_effect.reset_mask()
                detector.reset_tracker()
                capture_flash_until = now + 0.35
                print("[VanishCam] Background captured! Do the two-fingers-to-forehead gesture to vanish/reappear.")

            # Run gesture detection on the REAL raw frame so you can reappear while vanished!
            if bg_manager.has_background and not bg_manager.is_busy:
                gesture_status = detector.detect(raw_frame, now)
                if gesture_status.triggered:
                    state_machine.toggle(now)
                    action = "Vanishing" if state_machine.is_vanished_or_vanishing else "Reappearing"
                    print(f"[VanishCam] Gesture detected -> {action}")
            else:
                gesture_status = GestureStatus()

            state, _linear_vis, eased_vis = state_machine.update(now)

            # Compose output frame
            background = bg_manager.get_background(raw_frame.shape)
            display = fade_effect.apply(raw_frame, background, eased_vis, now)

            if now < capture_flash_until:
                alpha = (capture_flash_until - now) / 0.35
                white = np.full_like(display, 255)
                cv2.addWeighted(white, alpha * 0.45, display, 1.0 - alpha * 0.45, 0, display)

            if show_debug:
                draw_debug_overlay(display, gesture_status)

            draw_hud(
                img=display,
                state=state,
                bg_status=bg_status,
                bg_value=bg_value,
                has_background=bg_manager.has_background,
                gesture_status=gesture_status,
                fps=fps,
                show_hud=show_hud,
            )

            cv2.imshow(config.WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                break
            elif key == ord(" "):
                state_machine.force_visible()
                bg_manager.start_capture(now, skip_countdown=False)
                print("[VanishCam] Starting background capture countdown...")
            elif key in (ord("b"), ord("B")):
                state_machine.force_visible()
                bg_manager.start_capture(now, skip_countdown=True)
                print("[VanishCam] Capturing background immediately...")
            elif key in (ord("v"), ord("V")):
                if bg_manager.has_background:
                    state_machine.toggle(now)
                else:
                    print("[VanishCam] Capture a background first (press SPACE).")
            elif key in (ord("r"), ord("R")):
                state_machine.force_visible()
                detector.reset_tracker()
                fade_effect.reset_mask()
            elif key in (ord("d"), ord("D")):
                show_debug = not show_debug
            elif key in (ord("h"), ord("H")):
                show_hud = not show_hud
            elif key in (ord("f"), ord("F")):
                fullscreen = not fullscreen
                prop = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, prop)
    finally:
        detector.close()
        fade_effect.close()
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
