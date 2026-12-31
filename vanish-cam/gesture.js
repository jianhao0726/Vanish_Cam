// Pure gesture geometry, hold tracker, easing, and state machine for VanishCam Web.

export const WRIST = 0;
export const INDEX_PIP = 6;
export const INDEX_TIP = 8;
export const MIDDLE_MCP = 9;
export const MIDDLE_PIP = 10;
export const MIDDLE_TIP = 12;
export const RING_PIP = 14;
export const RING_TIP = 16;
export const PINKY_PIP = 18;
export const PINKY_TIP = 20;

export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const FINGER_EXTEND_RATIO = 1.12;
const FINGER_CURL_RATIO = 1.18;
const TWO_FINGER_MAX_GAP_RATIO = 0.48;

function dist2D(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * Returns true if index and middle fingers are extended & held together
 * while ring and pinky are curled/tucked.
 * Coordinates should already be scaled by (width, height) for aspect accuracy.
 */
export function isTwoFingersPose(pts) {
  if (!pts || pts.length < 21) return false;

  const wrist = pts[WRIST];
  const palmScale = dist2D(wrist, pts[MIDDLE_MCP]);
  if (palmScale < 1e-6) return false;

  const ratio = (tipIdx, pipIdx) => {
    const pipDist = dist2D(wrist, pts[pipIdx]);
    return pipDist < 1e-6 ? 0 : dist2D(wrist, pts[tipIdx]) / pipDist;
  };

  const indexRatio = ratio(INDEX_TIP, INDEX_PIP);
  const middleRatio = ratio(MIDDLE_TIP, MIDDLE_PIP);
  const ringRatio = ratio(RING_TIP, RING_PIP);
  const pinkyRatio = ratio(PINKY_TIP, PINKY_PIP);

  const indexExtended = indexRatio > FINGER_EXTEND_RATIO;
  const middleExtended = middleRatio > FINGER_EXTEND_RATIO;
  const ringCurled = ringRatio < FINGER_CURL_RATIO;
  const pinkyCurled = pinkyRatio < FINGER_CURL_RATIO;
  const distinctlyRaised =
    Math.min(indexRatio, middleRatio) > Math.max(ringRatio, pinkyRatio) + 0.06;

  const tipGap = dist2D(pts[INDEX_TIP], pts[MIDDLE_TIP]);
  const fingersTogether = tipGap / palmScale <= TWO_FINGER_MAX_GAP_RATIO;

  return (
    indexExtended &&
    middleExtended &&
    ringCurled &&
    pinkyCurled &&
    distinctlyRaised &&
    fingersTogether
  );
}

/**
 * Compute a generous forehead hit-zone { x1, y1, x2, y2 } in pixels.
 */
export function computeForeheadZone(box, frameW, frameH, eyeY = null) {
  const { originX: fx, originY: fy, width: fw, height: fh } = box;
  const x1 = Math.max(0, fx - 0.14 * fw);
  const x2 = Math.min(frameW - 1, fx + 1.14 * fw);
  // Extend above the box top because BlazeFace starts near eyebrows
  const y1 = Math.max(0, fy - 0.34 * fh);
  let y2 =
    eyeY !== null
      ? Math.min(frameH - 1, eyeY + 0.12 * fh)
      : Math.min(frameH - 1, fy + 0.44 * fh);

  if (y2 <= y1) {
    y2 = Math.min(frameH - 1, y1 + Math.max(12, 0.25 * fh));
  }
  return { x1, y1, x2, y2 };
}

export function pointInZone(pt, zone) {
  return pt.x >= zone.x1 && pt.x <= zone.x2 && pt.y >= zone.y1 && pt.y <= zone.y2;
}

export function easeInOutCubic(t) {
  const c = Math.min(1, Math.max(0, t));
  return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
}

export class GestureHoldTracker {
  constructor(holdSeconds = 0.7, cooldownSeconds = 1.25, releaseGraceSeconds = 0.18) {
    this.holdSeconds = holdSeconds;
    this.cooldownSeconds = cooldownSeconds;
    this.releaseGraceSeconds = releaseGraceSeconds;
    this._holdStart = null;
    this._lastActive = null;
    this._cooldownUntil = 0;
  }

  reset() {
    this._holdStart = null;
    this._lastActive = null;
  }

  update(active, nowSec) {
    if (nowSec < this._cooldownUntil) {
      this.reset();
      return { progress: 0, triggered: false, onCooldown: true };
    }

    if (active) {
      if (this._holdStart === null) this._holdStart = nowSec;
      this._lastActive = nowSec;
    } else if (this._holdStart !== null && this._lastActive !== null) {
      if (nowSec - this._lastActive > this.releaseGraceSeconds) {
        this.reset();
        return { progress: 0, triggered: false, onCooldown: false };
      }
    } else {
      return { progress: 0, triggered: false, onCooldown: false };
    }

    const elapsed = nowSec - this._holdStart;
    const progress = Math.min(1, Math.max(0, elapsed / Math.max(0.05, this.holdSeconds)));
    if (elapsed >= this.holdSeconds) {
      this.reset();
      this._cooldownUntil = nowSec + this.cooldownSeconds;
      return { progress: 1, triggered: true, onCooldown: false };
    }

    return { progress, triggered: false, onCooldown: false };
  }
}

export class VanishStateMachine {
  constructor(durationSeconds = 0.85) {
    this.durationSeconds = durationSeconds;
    this.state = "visible"; // "visible" | "vanishing" | "vanished" | "appearing"
    this.visibility = 1; // linear 1 (visible) .. 0 (vanished)
    this._lastTime = null;
  }

  get isVanishedOrVanishing() {
    return this.state === "vanished" || this.state === "vanishing";
  }

  toggle(nowSec) {
    this.update(nowSec);
    this.state = this.state === "visible" || this.state === "appearing" ? "vanishing" : "appearing";
  }

  forceVisible() {
    this.state = "visible";
    this.visibility = 1;
    this._lastTime = null;
  }

  update(nowSec) {
    if (this._lastTime === null) {
      this._lastTime = nowSec;
      return {
        state: this.state,
        linear: this.visibility,
        eased: easeInOutCubic(this.visibility),
      };
    }

    const dt = Math.max(0, nowSec - this._lastTime);
    this._lastTime = nowSec;
    const dur = Math.max(0.05, this.durationSeconds);

    if (this.state === "vanishing") {
      this.visibility = Math.max(0, this.visibility - dt / dur);
      if (this.visibility <= 0) this.state = "vanished";
    } else if (this.state === "appearing") {
      this.visibility = Math.min(1, this.visibility + dt / dur);
      if (this.visibility >= 1) this.state = "visible";
    }

    return {
      state: this.state,
      linear: this.visibility,
      eased: easeInOutCubic(this.visibility),
    };
  }
}
