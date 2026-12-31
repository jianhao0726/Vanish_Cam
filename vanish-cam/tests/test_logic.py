"""Unit tests for VanishCam core logic (gesture math, hold tracker, state machine, fade blend)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from background_manager import BackgroundManager  # noqa: E402
from effects import (  # noqa: E402
    VanishStateMachine,
    blend_fade_frame,
    ease_in_out_cubic,
    refine_person_mask,
)
from gesture_detector import (  # noqa: E402
    GestureHoldTracker,
    compute_forehead_zone,
    is_two_fingers_pose,
    point_in_zone,
)


def _make_hand(
    index_ext: float = 1.6,
    middle_ext: float = 1.6,
    ring_ext: float = 0.85,
    pinky_ext: float = 0.85,
    index_middle_gap: float = 10.0,
):
    """Build synthetic 21-point hand coordinates centered around wrist (0, 0)."""
    pts = [(0.0, 0.0)] * 21
    # Palm reference (middle MCP) at distance 100 from wrist
    pts[9] = (0.0, -100.0)

    # Index: PIP at distance 100, TIP scaled by index_ext
    pts[5] = (-15.0, -90.0)
    pts[6] = (-index_middle_gap * 0.5, -100.0)
    pts[8] = (-index_middle_gap * 0.5, -100.0 * index_ext)

    # Middle: PIP at distance 100, TIP scaled by middle_ext
    pts[10] = (index_middle_gap * 0.5, -100.0)
    pts[12] = (index_middle_gap * 0.5, -100.0 * middle_ext)

    # Ring & pinky
    pts[14] = (28.0, -95.0)
    pts[16] = (28.0, -95.0 * ring_ext)
    pts[18] = (46.0, -85.0)
    pts[20] = (46.0, -85.0 * pinky_ext)
    return pts


class TestGestureLogic(unittest.TestCase):
    def test_two_fingers_together_detected(self):
        hand = _make_hand(index_ext=1.55, middle_ext=1.60, ring_ext=0.80, pinky_ext=0.75, index_middle_gap=18.0)
        self.assertTrue(is_two_fingers_pose(hand))

    def test_v_sign_spread_rejected(self):
        hand = _make_hand(index_ext=1.55, middle_ext=1.60, ring_ext=0.80, pinky_ext=0.75, index_middle_gap=80.0)
        self.assertFalse(is_two_fingers_pose(hand))

    def test_open_hand_rejected(self):
        hand = _make_hand(index_ext=1.55, middle_ext=1.60, ring_ext=1.55, pinky_ext=1.50, index_middle_gap=18.0)
        self.assertFalse(is_two_fingers_pose(hand))

    def test_fist_rejected(self):
        hand = _make_hand(index_ext=0.80, middle_ext=0.80, ring_ext=0.80, pinky_ext=0.80, index_middle_gap=12.0)
        self.assertFalse(is_two_fingers_pose(hand))

    def test_forehead_zone_and_hit_test(self):
        zone = compute_forehead_zone((200, 150, 160, 180), frame_w=640, frame_h=480, eye_y=215.0)
        self.assertTrue(point_in_zone((280, 160), zone))
        self.assertFalse(point_in_zone((50, 50), zone))
        self.assertFalse(point_in_zone((280, 420), zone))

    def test_hold_tracker_grace_and_cooldown(self):
        tracker = GestureHoldTracker(hold_seconds=0.5, cooldown_seconds=1.0, release_grace_seconds=0.15)
        progress, trig, cd = tracker.update(True, 0.0)
        self.assertFalse(trig)
        self.assertAlmostEqual(progress, 0.0)

        # Progress advances while active
        progress, trig, cd = tracker.update(True, 0.20)
        self.assertFalse(trig)
        self.assertAlmostEqual(progress, 0.4)

        # Brief dropout within grace period (0.10s <= 0.15s) preserves progress
        progress, trig, cd = tracker.update(False, 0.30)
        self.assertFalse(trig)
        self.assertAlmostEqual(progress, 0.6)

        # Resume and complete hold
        progress, trig, cd = tracker.update(True, 0.55)
        self.assertTrue(trig)
        self.assertEqual(progress, 1.0)
        self.assertFalse(cd)

        # Immediate repeat is blocked by cooldown
        progress, trig, cd = tracker.update(True, 0.9)
        self.assertFalse(trig)
        self.assertTrue(cd)

        # After cooldown expires, can trigger again
        progress, trig, cd = tracker.update(True, 1.6)
        self.assertFalse(trig)
        self.assertFalse(cd)


class TestEffectsAndState(unittest.TestCase):
    def test_easing_bounds(self):
        self.assertAlmostEqual(ease_in_out_cubic(0.0), 0.0)
        self.assertAlmostEqual(ease_in_out_cubic(0.5), 0.5)
        self.assertAlmostEqual(ease_in_out_cubic(1.0), 1.0)
        self.assertLess(ease_in_out_cubic(0.2), 0.2)
        self.assertGreater(ease_in_out_cubic(0.8), 0.8)

    def test_state_machine_full_cycle_and_mid_reversal(self):
        sm = VanishStateMachine(vanish_duration=1.0, appear_duration=1.0)
        self.assertEqual(sm.update(0.0)[0], "visible")

        # Toggle to vanish
        sm.toggle(0.0)
        state, lin, _ = sm.update(0.5)
        self.assertEqual(state, "vanishing")
        self.assertAlmostEqual(lin, 0.5)

        # Mid-transition toggle reverses smoothly back toward visible
        sm.toggle(0.5)
        state, lin, _ = sm.update(0.75)
        self.assertEqual(state, "appearing")
        self.assertAlmostEqual(lin, 0.75)

        state, lin, _ = sm.update(1.5)
        self.assertEqual(state, "visible")
        self.assertAlmostEqual(lin, 1.0)

        # Full vanish and reappear
        sm.toggle(2.0)
        state, lin, _ = sm.update(3.5)
        self.assertEqual(state, "vanished")
        self.assertAlmostEqual(lin, 0.0)

        sm.toggle(4.0)
        state, lin, _ = sm.update(5.2)
        self.assertEqual(state, "visible")
        self.assertAlmostEqual(lin, 1.0)

    def test_fade_blending_and_mask_refine(self):
        live = np.full((64, 64, 3), 200, dtype=np.uint8)
        bg = np.full((64, 64, 3), 40, dtype=np.uint8)
        raw_mask = np.zeros((64, 64), dtype=np.float32)
        raw_mask[16:48, 16:48] = 1.0

        mask = refine_person_mask(raw_mask, feather_ksize=5)
        self.assertEqual(mask.shape, (64, 64))
        self.assertAlmostEqual(float(mask[32, 32]), 1.0, places=3)
        self.assertAlmostEqual(float(mask[0, 0]), 0.0, places=3)

        # Half visible: center = 0.5 * 200 + 0.5 * 40 = 120, corner = 40
        out_half = blend_fade_frame(live, bg, mask, 0.5)
        self.assertEqual(int(out_half[32, 32, 0]), 120)
        self.assertEqual(int(out_half[0, 0, 0]), 40)

        # Fully vanished
        out_gone = blend_fade_frame(live, bg, mask, 0.0)
        self.assertEqual(int(out_gone[32, 32, 0]), 40)

        # Fully visible
        out_vis = blend_fade_frame(live, bg, mask, 1.0)
        self.assertEqual(int(out_vis[32, 32, 0]), 200)

    def test_background_median_capture(self):
        bm = BackgroundManager(countdown_seconds=0.0, capture_frames=3)
        bm.start_capture(now=0.0, skip_countdown=True)
        f1 = np.full((10, 10, 3), 10, dtype=np.uint8)
        f2 = np.full((10, 10, 3), 12, dtype=np.uint8)
        f3 = np.full((10, 10, 3), 250, dtype=np.uint8)  # outlier spike

        self.assertEqual(bm.update(f1, 0.1)[0], "capturing")
        self.assertEqual(bm.update(f2, 0.2)[0], "capturing")
        status, progress = bm.update(f3, 0.3)
        self.assertEqual(status, "done")
        self.assertEqual(progress, 1.0)
        bg = bm.get_background((10, 10, 3))
        self.assertIsNotNone(bg)
        self.assertEqual(int(bg[0, 0, 0]), 12)  # median filters out spike


if __name__ == "__main__":
    unittest.main()
