"""Central configuration for VanishCam."""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# Official Google MediaPipe Tasks models (auto-downloaded on first run)
MODEL_URLS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    ),
    "blaze_face_short_range.tflite": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
    ),
    "selfie_segmenter_landscape.tflite": (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite"
    ),
}

# Camera settings
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MIRROR_CAMERA = True
WINDOW_NAME = "VanishCam"

# Background capture settings
BG_COUNTDOWN_SECONDS = 3.0
BG_CAPTURE_FRAMES = 20

# Smooth fade / dissolve settings
VANISH_DURATION_SECONDS = 0.85
APPEAR_DURATION_SECONDS = 0.85
MASK_EMA_ALPHA = 0.65        # Higher = faster response, lower = smoother edges
MASK_FEATHER_KSIZE = 21      # Must be odd; softens silhouette border
MASK_THRESHOLD_LOW = 0.25    # Ramp start for cleaner alpha matte
MASK_THRESHOLD_HIGH = 0.72   # Ramp end for solid person interior
FULL_BACKGROUND_BLEND = True # True: blend against empty room when fully vanished

# Two-fingers-to-forehead gesture settings
GESTURE_HOLD_SECONDS = 0.75      # How long to hold gesture to trigger
GESTURE_COOLDOWN_SECONDS = 1.25  # Pause after trigger so you don't double-toggle
GESTURE_RELEASE_GRACE_SECONDS = 0.18  # Tolerates brief frame dropouts
FACE_CACHE_SECONDS = 1.0         # Keeps forehead box alive when hand covers face

# Finger geometry ratios (scale-invariant)
FINGER_EXTEND_RATIO = 1.12       # tip_dist / pip_dist > ratio => extended
FINGER_CURL_RATIO = 1.18         # tip_dist / pip_dist < ratio => curled/tucked
TWO_FINGER_MAX_GAP_RATIO = 0.48  # index-middle tip dist / palm scale
MIN_HAND_CONFIDENCE = 0.55
MIN_FACE_CONFIDENCE = 0.50

# HUD & visual appearance (BGR)
COLOR_ACCENT = (255, 210, 60)     # Soft cyan-gold progress ring
COLOR_VANISHED = (180, 140, 255)  # Subtle violet badge when vanished
COLOR_VISIBLE = (120, 230, 140)   # Soft green badge when visible
COLOR_TEXT = (245, 245, 245)
COLOR_SHADOW = (15, 15, 15)
SHOW_HUD_DEFAULT = True
SHOW_DEBUG_DEFAULT = False
