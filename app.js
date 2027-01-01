import {
  FilesetResolver,
  HandLandmarker,
  FaceDetector,
  ImageSegmenter,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";

import {
  HAND_CONNECTIONS,
  INDEX_TIP,
  MIDDLE_TIP,
  GestureHoldTracker,
  VanishStateMachine,
  computeForeheadZone,
  isTwoFingersPose,
  pointInZone,
} from "./gesture.js";

const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const HAND_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const FACE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";
const SEGMENTER_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite";

const FACE_CACHE_SEC = 1.0;
const MASK_EMA_ALPHA = 0.72;
const MASK_LOW = 0.35;
const MASK_HIGH = 0.65;
const SEG_WIDTH = 320;
const SEG_HEIGHT = 180;

// Automatic person-free background learning settings
const BG_PERSON_THRESHOLD = 0.14; // Pixels above this are treated as person/shadow
const BG_DILATE_RADIUS = 8;       // Safety pad on 320x180 mask so hair/edges never leak into bg
const BG_LEARN_ALPHA = 0.08;      // Gradual adaptation to lighting shifts
const BG_LEARN_EVERY_N = 4;       // Update learned bg every Nth visible frame for high FPS
const BG_WARMUP_FRAMES = 6;       // Update every frame during initial startup
const BG_HOLE_BLUR_PX = 20;       // Softens ONLY never-seen occluded areas behind you

// DOM references
const stage = document.getElementById("stage");
const video = document.getElementById("webcam");
const outputCanvas = document.getElementById("outputCanvas");
const outCtx = outputCanvas.getContext("2d");

const hudTop = document.getElementById("hudTop");
const hudBottom = document.getElementById("hudBottom");
const statusPill = document.getElementById("statusPill");
const statusText = document.getElementById("statusText");
const fpsBadge = document.getElementById("fpsBadge");

const startOverlay = document.getElementById("startOverlay");
const startBtn = document.getElementById("startBtn");
const startNote = document.getElementById("startNote");

const toggleVanishBtn = document.getElementById("toggleVanishBtn");
const resetBtn = document.getElementById("resetBtn");
const soundBtn = document.getElementById("soundBtn");
const blurBtn = document.getElementById("blurBtn");
const debugBtn = document.getElementById("debugBtn");
const fullscreenBtn = document.getElementById("fullscreenBtn");

const settingsToggleBtn = document.getElementById("settingsToggleBtn");
const settingsPanel = document.getElementById("settingsPanel");
const settingsCloseBtn = document.getElementById("settingsCloseBtn");
const cameraSelect = document.getElementById("cameraSelect");
const fadeDurationInput = document.getElementById("fadeDurationInput");
const fadeDurationOut = document.getElementById("fadeDurationOut");
const holdTimeInput = document.getElementById("holdTimeInput");
const holdTimeOut = document.getElementById("holdTimeOut");
const soundToggle = document.getElementById("soundToggle");
const soundVolumeInput = document.getElementById("soundVolumeInput");
const soundVolumeOut = document.getElementById("soundVolumeOut");
const blurToggle = document.getElementById("blurToggle");
const blurStrengthInput = document.getElementById("blurStrengthInput");
const blurStrengthOut = document.getElementById("blurStrengthOut");
const mirrorToggle = document.getElementById("mirrorToggle");
const debugToggle = document.getElementById("debugToggle");
const hudToggle = document.getElementById("hudToggle");
const resetBgBtn = document.getElementById("resetBgBtn");

// Offscreen canvases for zero-flip mismatch & fast GPU-accelerated compositing
const rawCanvas = document.createElement("canvas");
const rawCtx = rawCanvas.getContext("2d", { willReadFrequently: true });

const bgCanvas = document.createElement("canvas");
const bgCtx = bgCanvas.getContext("2d");

const bgFillCanvas = document.createElement("canvas");
const bgFillCtx = bgFillCanvas.getContext("2d");

const bgBlurCanvas = document.createElement("canvas");
const bgBlurCtx = bgBlurCanvas.getContext("2d");

const bgHoleMaskCanvas = document.createElement("canvas");
const bgHoleMaskCtx = bgHoleMaskCanvas.getContext("2d");

const bgTempCanvas = document.createElement("canvas");
const bgTempCtx = bgTempCanvas.getContext("2d");

const personCanvas = document.createElement("canvas");
const personCtx = personCanvas.getContext("2d");

const segInputCanvas = document.createElement("canvas");
segInputCanvas.width = SEG_WIDTH;
segInputCanvas.height = SEG_HEIGHT;
const segInputCtx = segInputCanvas.getContext("2d");

const maskCanvas = document.createElement("canvas");
const maskCtx = maskCanvas.getContext("2d");

const blurCanvas = document.createElement("canvas");
const blurCtx = blurCanvas.getContext("2d");
const supportsCanvasFilter = typeof outCtx.filter === "string";

// Runtime state
let handLandmarker = null;
let faceDetector = null;
let imageSegmenter = null;
let mediaStream = null;
let running = false;
let rafId = null;

let mirror = true;
let soundEnabled = true;
let soundVolume = 0.7;
let blurBackground = false;
let blurAmount = 12;
let showDebug = false;
let showHud = true;

// Web Audio synthesized teleport sound effects (no external audio files needed)
let audioCtx = null;
let noiseBuffer = null;

function ensureAudioContext() {
  const AudioCtor = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtor) return null;
  if (!audioCtx) {
    audioCtx = new AudioCtor();
  }
  if (audioCtx.state === "suspended") {
    audioCtx.resume().catch(() => {});
  }
  if (!noiseBuffer) {
    const length = Math.floor(audioCtx.sampleRate * 0.45);
    noiseBuffer = audioCtx.createBuffer(1, length, audioCtx.sampleRate);
    const data = noiseBuffer.getChannelData(0);
    for (let i = 0; i < length; i++) {
      data[i] = Math.random() * 2 - 1;
    }
  }
  return audioCtx;
}

function playTeleportSound(isVanishing) {
  if (!soundEnabled || soundVolume <= 0) return;
  const ctx = ensureAudioContext();
  if (!ctx) return;

  const t = ctx.currentTime;
  const master = ctx.createGain();
  master.gain.setValueAtTime(soundVolume * 0.45, t);
  master.connect(ctx.destination);

  if (isVanishing) {
    // Upward zip chirp (teleport vanish)
    const osc1 = ctx.createOscillator();
    const g1 = ctx.createGain();
    osc1.type = "triangle";
    osc1.frequency.setValueAtTime(460, t);
    osc1.frequency.exponentialRampToValueAtTime(2600, t + 0.22);
    g1.gain.setValueAtTime(0.001, t);
    g1.gain.linearRampToValueAtTime(0.65, t + 0.015);
    g1.gain.exponentialRampToValueAtTime(0.001, t + 0.26);
    osc1.connect(g1).connect(master);
    osc1.start(t);
    osc1.stop(t + 0.28);

    // High shimmer overtone
    const osc2 = ctx.createOscillator();
    const g2 = ctx.createGain();
    osc2.type = "sine";
    osc2.frequency.setValueAtTime(920, t);
    osc2.frequency.exponentialRampToValueAtTime(4200, t + 0.19);
    g2.gain.setValueAtTime(0.001, t);
    g2.gain.linearRampToValueAtTime(0.28, t + 0.01);
    g2.gain.exponentialRampToValueAtTime(0.001, t + 0.21);
    osc2.connect(g2).connect(master);
    osc2.start(t);
    osc2.stop(t + 0.23);

    // Airy downward-swept whoosh
    const noise = ctx.createBufferSource();
    noise.buffer = noiseBuffer;
    const filter = ctx.createBiquadFilter();
    filter.type = "bandpass";
    filter.Q.setValueAtTime(1.4, t);
    filter.frequency.setValueAtTime(2400, t);
    filter.frequency.exponentialRampToValueAtTime(420, t + 0.34);
    const ng = ctx.createGain();
    ng.gain.setValueAtTime(0.001, t);
    ng.gain.linearRampToValueAtTime(0.55, t + 0.03);
    ng.gain.exponentialRampToValueAtTime(0.001, t + 0.36);
    noise.connect(filter).connect(ng).connect(master);
    noise.start(t);
    noise.stop(t + 0.38);
  } else {
    // Rising materialize whoosh
    const noise = ctx.createBufferSource();
    noise.buffer = noiseBuffer;
    const filter = ctx.createBiquadFilter();
    filter.type = "bandpass";
    filter.Q.setValueAtTime(1.3, t);
    filter.frequency.setValueAtTime(380, t);
    filter.frequency.exponentialRampToValueAtTime(2500, t + 0.2);
    const ng = ctx.createGain();
    ng.gain.setValueAtTime(0.001, t);
    ng.gain.linearRampToValueAtTime(0.5, t + 0.08);
    ng.gain.exponentialRampToValueAtTime(0.001, t + 0.26);
    noise.connect(filter).connect(ng).connect(master);
    noise.start(t);
    noise.stop(t + 0.28);

    // Downward-settling teleport pop
    const osc1 = ctx.createOscillator();
    const g1 = ctx.createGain();
    osc1.type = "sine";
    osc1.frequency.setValueAtTime(2100, t);
    osc1.frequency.exponentialRampToValueAtTime(540, t + 0.2);
    g1.gain.setValueAtTime(0.001, t);
    g1.gain.linearRampToValueAtTime(0.6, t + 0.015);
    g1.gain.exponentialRampToValueAtTime(0.001, t + 0.25);
    osc1.connect(g1).connect(master);
    osc1.start(t);
    osc1.stop(t + 0.27);

    // Gentle arrival chime
    const osc2 = ctx.createOscillator();
    const g2 = ctx.createGain();
    osc2.type = "triangle";
    osc2.frequency.setValueAtTime(1046.5, t + 0.06);
    osc2.frequency.exponentialRampToValueAtTime(1318.5, t + 0.16);
    g2.gain.setValueAtTime(0.001, t + 0.06);
    g2.gain.linearRampToValueAtTime(0.24, t + 0.08);
    g2.gain.exponentialRampToValueAtTime(0.001, t + 0.36);
    osc2.connect(g2).connect(master);
    osc2.start(t + 0.06);
    osc2.stop(t + 0.38);
  }
}

// Automatic learned background state
let bgPixels = null;       // Float32Array (w * h * 3)
let bgKnown = null;        // Uint8Array (w * h): 1 = confirmed empty room pixel
let bgKnownCount = 0;
let bgDirty = false;
let bgHasCanvas = false;
let bgLastRebuildSec = -1e9;
let learnFrameCount = 0;
let bgMapW = 0;
let bgMapH = 0;
let bgMapMW = 0;
let bgMapMH = 0;
let bgMapX = null;
let bgMapY = null;

let prevMask = null;       // Float32Array for temporal EMA smoothing
let maskImageData = null;

let lastForeheadZone = null;
let lastFaceTime = -1e9;
let lastTimestampMs = -1;
let prevFrameSec = performance.now() / 1000;
let smoothedFps = 0;
let lastVideoTime = -1;

const holdTracker = new GestureHoldTracker(0.7, 1.25, 0.18);
const stateMachine = new VanishStateMachine(0.85);

function setStatus(state, label) {
  statusPill.dataset.state = state;
  statusText.textContent = label;
}

function nextTimestampMs(nowSec) {
  let ts = Math.round(nowSec * 1000);
  if (ts <= lastTimestampMs) ts = lastTimestampMs + 1;
  lastTimestampMs = ts;
  return ts;
}

async function createTaskWithFallback(createFn, vision, options) {
  try {
    return await createFn(vision, {
      ...options,
      baseOptions: { ...options.baseOptions, delegate: "GPU" },
    });
  } catch (gpuErr) {
    console.warn("GPU delegate unavailable, falling back to CPU:", gpuErr);
    return await createFn(vision, {
      ...options,
      baseOptions: { ...options.baseOptions, delegate: "CPU" },
    });
  }
}

async function initModels() {
  startNote.classList.remove("error");
  startNote.textContent = "Loading MediaPipe vision models (first load ~8 MB)...";
  setStatus("loading", "Loading AI models...");

  const vision = await FilesetResolver.forVisionTasks(WASM_URL);

  const [hand, face, segmenter] = await Promise.all([
    createTaskWithFallback(
      (v, opts) => HandLandmarker.createFromOptions(v, opts),
      vision,
      {
        baseOptions: { modelAssetPath: HAND_MODEL_URL },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.55,
        minTrackingConfidence: 0.55,
      }
    ),
    createTaskWithFallback(
      (v, opts) => FaceDetector.createFromOptions(v, opts),
      vision,
      {
        baseOptions: { modelAssetPath: FACE_MODEL_URL },
        runningMode: "VIDEO",
        minDetectionConfidence: 0.5,
      }
    ),
    createTaskWithFallback(
      (v, opts) => ImageSegmenter.createFromOptions(v, opts),
      vision,
      {
        baseOptions: { modelAssetPath: SEGMENTER_MODEL_URL },
        runningMode: "VIDEO",
        outputConfidenceMasks: true,
        outputCategoryMask: false,
      }
    ),
  ]);

  handLandmarker = hand;
  faceDetector = face;
  imageSegmenter = segmenter;
}

async function populateCameras(activeDeviceId = null) {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  const devices = await navigator.mediaDevices.enumerateDevices();
  const cams = devices.filter((d) => d.kind === "videoinput");
  cameraSelect.innerHTML = "";
  cams.forEach((cam, idx) => {
    const opt = document.createElement("option");
    opt.value = cam.deviceId;
    opt.textContent = cam.label || `Camera ${idx + 1}`;
    if (activeDeviceId && cam.deviceId === activeDeviceId) opt.selected = true;
    cameraSelect.appendChild(opt);
  });
}

async function startCamera(deviceId = null) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("Your browser does not support webcam access (requires HTTPS or localhost).");
  }

  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }

  const videoConstraints = deviceId
    ? { deviceId: { exact: deviceId }, width: { ideal: 1920 }, height: { ideal: 1080 } }
    : { facingMode: "user", width: { ideal: 1920 }, height: { ideal: 1080 } };

  mediaStream = await navigator.mediaDevices.getUserMedia({
    video: videoConstraints,
    audio: false,
  });

  video.srcObject = mediaStream;
  await video.play();

  const track = mediaStream.getVideoTracks()[0];
  await populateCameras(track?.getSettings?.().deviceId ?? null);

  syncCanvasSizes();
  resetLearnedBackground();
  lastVideoTime = -1;
}

function resetLearnedBackground() {
  bgPixels = null;
  bgKnown = null;
  bgKnownCount = 0;
  bgDirty = false;
  bgHasCanvas = false;
  bgLastRebuildSec = -1e9;
  learnFrameCount = 0;
  prevMask = null;
}

function syncCanvasSizes() {
  const w = video.videoWidth || 1280;
  const h = video.videoHeight || 720;
  if (outputCanvas.width !== w || outputCanvas.height !== h) {
    outputCanvas.width = w;
    outputCanvas.height = h;
    rawCanvas.width = w;
    rawCanvas.height = h;
    bgCanvas.width = w;
    bgCanvas.height = h;
    bgFillCanvas.width = w;
    bgFillCanvas.height = h;
    bgBlurCanvas.width = w;
    bgBlurCanvas.height = h;
    bgHoleMaskCanvas.width = w;
    bgHoleMaskCanvas.height = h;
    bgTempCanvas.width = w;
    bgTempCanvas.height = h;
    personCanvas.width = w;
    personCanvas.height = h;

    resetLearnedBackground();
    stateMachine.forceVisible();
  }
}

/**
 * Exact O(w * h) separable binary mask dilation using two-pass distance checks.
 * Pads the person silhouette so hair fringes, clothes, and edges never leak into
 * the automatically learned background.
 */
function dilateBinaryMask(src, w, h, radius) {
  const horiz = new Uint8Array(w * h);
  const out = new Uint8Array(w * h);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    let lastOne = -1e9;
    for (let x = 0; x < w; x++) {
      if (src[row + x]) lastOne = x;
      if (x - lastOne <= radius) horiz[row + x] = 1;
    }
    lastOne = 1e9;
    for (let x = w - 1; x >= 0; x--) {
      if (src[row + x]) lastOne = x;
      if (lastOne - x <= radius) horiz[row + x] = 1;
    }
  }

  for (let x = 0; x < w; x++) {
    let lastOne = -1e9;
    for (let y = 0; y < h; y++) {
      if (horiz[y * w + x]) lastOne = y;
      if (y - lastOne <= radius) out[y * w + x] = 1;
    }
    lastOne = 1e9;
    for (let y = h - 1; y >= 0; y--) {
      if (horiz[y * w + x]) lastOne = y;
      if (lastOne - y <= radius) out[y * w + x] = 1;
    }
  }

  return out;
}

function ensureBgIndexMaps(w, h, mw, mh) {
  if (bgMapW === w && bgMapH === h && bgMapMW === mw && bgMapMH === mh) return;
  bgMapW = w;
  bgMapH = h;
  bgMapMW = mw;
  bgMapMH = mh;
  bgMapX = new Int32Array(w);
  bgMapY = new Int32Array(h);
  for (let x = 0; x < w; x++) {
    bgMapX[x] = Math.min(mw - 1, Math.floor((x * mw) / w));
  }
  for (let y = 0; y < h; y++) {
    bgMapY[y] = Math.min(mh - 1, Math.floor((y * mh) / h)) * mw;
  }
}

/**
 * Runs segmentation once per frame (when needed) and returns:
 *   { raw: Float32Array, mw, mh } — caller must NOT close masks after this returns.
 * Updates maskCanvas & personCanvas only when buildCutout is true.
 */
function runSegmentation(tsMs, w, h, buildCutout, learnBg) {
  segInputCtx.drawImage(rawCanvas, 0, 0, SEG_WIDTH, SEG_HEIGHT);
  const segResult = imageSegmenter.segmentForVideo(segInputCanvas, tsMs);
  const masks = segResult.confidenceMasks;
  if (!masks || masks.length === 0) return false;

  // Single-output selfie_segmenter uses index 0 for person; multi-output uses index 1
  const personMask = masks.length >= 2 ? masks[1] : masks[0];
  const mw = personMask.width;
  const mh = personMask.height;
  const raw = personMask.getAsFloat32Array();
  const len = mw * mh;

  if (learnBg) {
    updateAutoBackground(raw, mw, mh, w, h);
  }

  if (buildCutout) {
    if (maskCanvas.width !== mw || maskCanvas.height !== mh) {
      maskCanvas.width = mw;
      maskCanvas.height = mh;
      maskImageData = maskCtx.createImageData(mw, mh);
      prevMask = new Float32Array(len);
    } else if (!prevMask || prevMask.length !== len) {
      prevMask = new Float32Array(len);
    }

    const pixels = maskImageData.data;
    const denom = Math.max(0.001, MASK_HIGH - MASK_LOW);
    const invEma = 1 - MASK_EMA_ALPHA;

    for (let i = 0; i < len; i++) {
      let v = (raw[i] - MASK_LOW) / denom;
      if (v < 0) v = 0;
      else if (v > 1) v = 1;

      const smoothed = MASK_EMA_ALPHA * v + invEma * prevMask[i];
      prevMask[i] = smoothed;

      const p = i * 4;
      pixels[p] = 255;
      pixels[p + 1] = 255;
      pixels[p + 2] = 255;
      pixels[p + 3] = Math.round(smoothed * 255);
    }

    maskCtx.putImageData(maskImageData, 0, 0);

    personCtx.save();
    personCtx.clearRect(0, 0, w, h);
    personCtx.globalCompositeOperation = "source-over";
    personCtx.imageSmoothingEnabled = true;
    personCtx.imageSmoothingQuality = "high";
    personCtx.drawImage(maskCanvas, 0, 0, w, h);
    personCtx.globalCompositeOperation = "source-in";
    personCtx.drawImage(rawCanvas, 0, 0, w, h);
    personCtx.restore();
  }

  // Free WASM mask buffers every frame
  for (const m of masks) m.close();
  return true;
}

/**
 * Automatically learns every confirmed person-free pixel from the live webcam.
 * Pixels covered by the user (plus a dilated safety margin) are never written.
 */
function updateAutoBackground(rawMask, mw, mh, w, h) {
  const total = w * h;
  if (!bgPixels || bgPixels.length !== total * 3 || !bgKnown || bgKnown.length !== total) {
    bgPixels = new Float32Array(total * 3);
    bgKnown = new Uint8Array(total);
    bgKnownCount = 0;
    bgHasCanvas = false;
  }

  // Build padded person mask at low res so edges/hair/shadows don't contaminate background
  const bin = new Uint8Array(mw * mh);
  for (let i = 0; i < rawMask.length; i++) {
    if (rawMask[i] > BG_PERSON_THRESHOLD) bin[i] = 1;
  }
  const padded = dilateBinaryMask(bin, mw, mh, BG_DILATE_RADIUS);

  ensureBgIndexMaps(w, h, mw, mh);
  const frame = rawCtx.getImageData(0, 0, w, h).data;
  const invAlpha = 1 - BG_LEARN_ALPHA;
  let updated = false;

  for (let y = 0; y < h; y++) {
    const maskRowOffset = bgMapY[y];
    const rowPx = y * w;
    for (let x = 0; x < w; x++) {
      if (padded[maskRowOffset + bgMapX[x]]) continue;

      const idx = rowPx + x;
      const p3 = idx * 3;
      const p4 = idx * 4;
      const r = frame[p4];
      const g = frame[p4 + 1];
      const b = frame[p4 + 2];

      if (bgKnown[idx] === 0) {
        bgPixels[p3] = r;
        bgPixels[p3 + 1] = g;
        bgPixels[p3 + 2] = b;
        bgKnown[idx] = 1;
        bgKnownCount += 1;
        updated = true;
      } else {
        bgPixels[p3] = BG_LEARN_ALPHA * r + invAlpha * bgPixels[p3];
        bgPixels[p3 + 1] = BG_LEARN_ALPHA * g + invAlpha * bgPixels[p3 + 1];
        bgPixels[p3 + 2] = BG_LEARN_ALPHA * b + invAlpha * bgPixels[p3 + 2];
        updated = true;
      }
    }
  }

  if (updated) bgDirty = true;
}

/**
 * Renders the learned background to bgCanvas:
 *  - Every real revealed background pixel (bgKnown === 1) is copied RAZOR SHARP.
 *  - Any still-occluded region behind you (bgKnown === 0) is smoothly filled via
 *    distance-weighted horizontal interpolation + soft blur ONLY inside the hole,
 *    so there is never a ghost silhouette or streak lines even if you vanish immediately.
 */
function rebuildBackgroundCanvas(w, h, nowSec) {
  if (!bgPixels || !bgKnown || bgKnownCount === 0) {
    // Fallback if literally 100% of frame was covered so far
    bgCtx.drawImage(rawCanvas, 0, 0, w, h);
    bgHasCanvas = true;
    bgDirty = false;
    bgLastRebuildSec = nowSec;
    return;
  }

  const total = w * h;
  const imgData = bgFillCtx.createImageData(w, h);
  const out = imgData.data;
  const holeImg = bgHoleMaskCtx.createImageData(w, h);
  const holeOut = holeImg.data;
  const rowHasKnown = new Uint8Array(h);
  let hasAnyHole = bgKnownCount < total;

  // Scratch row arrays for distance-weighted horizontal fill
  const leftDist = new Int32Array(w);
  const leftR = new Float32Array(w);
  const leftG = new Float32Array(w);
  const leftB = new Float32Array(w);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    let lastX = -1;
    let lr = 0, lg = 0, lb = 0;

    // Left-to-right pass
    for (let x = 0; x < w; x++) {
      const idx = row + x;
      if (bgKnown[idx]) {
        const p3 = idx * 3;
        lr = bgPixels[p3];
        lg = bgPixels[p3 + 1];
        lb = bgPixels[p3 + 2];
        lastX = x;
        rowHasKnown[y] = 1;
        leftDist[x] = 0;
        leftR[x] = lr;
        leftG[x] = lg;
        leftB[x] = lb;
      } else if (lastX >= 0) {
        leftDist[x] = x - lastX;
        leftR[x] = lr;
        leftG[x] = lg;
        leftB[x] = lb;
      } else {
        leftDist[x] = 1e9;
      }
    }

    // Right-to-left pass & write exact or interpolated RGB
    let nextX = -1;
    let rr = 0, rg = 0, rb = 0;
    for (let x = w - 1; x >= 0; x--) {
      const idx = row + x;
      const p4 = idx * 4;
      if (bgKnown[idx]) {
        const p3 = idx * 3;
        rr = bgPixels[p3];
        rg = bgPixels[p3 + 1];
        rb = bgPixels[p3 + 2];
        nextX = x;
        out[p4] = Math.round(rr);
        out[p4 + 1] = Math.round(rg);
        out[p4 + 2] = Math.round(rb);
        out[p4 + 3] = 255;
        holeOut[p4 + 3] = 0; // known pixel stays crisp
        continue;
      }

      holeOut[p4] = 255;
      holeOut[p4 + 1] = 255;
      holeOut[p4 + 2] = 255;
      holeOut[p4 + 3] = 255; // mark as hole to soften

      const dL = leftDist[x];
      const dR = nextX >= 0 ? nextX - x : 1e9;
      if (dL < 1e9 && dR < 1e9) {
        const invSum = 1 / (dL + dR);
        out[p4] = Math.round((leftR[x] * dR + rr * dL) * invSum);
        out[p4 + 1] = Math.round((leftG[x] * dR + rg * dL) * invSum);
        out[p4 + 2] = Math.round((leftB[x] * dR + rb * dL) * invSum);
        out[p4 + 3] = 255;
      } else if (dL < 1e9) {
        out[p4] = Math.round(leftR[x]);
        out[p4 + 1] = Math.round(leftG[x]);
        out[p4 + 2] = Math.round(leftB[x]);
        out[p4 + 3] = 255;
      } else if (dR < 1e9) {
        out[p4] = Math.round(rr);
        out[p4 + 1] = Math.round(rg);
        out[p4 + 2] = Math.round(rb);
        out[p4 + 3] = 255;
      } else {
        out[p4 + 3] = 255;
      }
    }
  }

  // Fill any rare row that was 100% occluded from the nearest known row
  for (let y = 0; y < h; y++) {
    if (rowHasKnown[y]) continue;
    let srcY = -1;
    for (let offset = 1; offset < h; offset++) {
      if (y - offset >= 0 && rowHasKnown[y - offset]) {
        srcY = y - offset;
        break;
      }
      if (y + offset < h && rowHasKnown[y + offset]) {
        srcY = y + offset;
        break;
      }
    }
    if (srcY >= 0) {
      const dstStart = y * w * 4;
      const srcStart = srcY * w * 4;
      out.set(out.subarray(srcStart, srcStart + w * 4), dstStart);
    }
  }

  bgFillCtx.putImageData(imgData, 0, 0);

  // Draw sharp known pixels directly
  bgCtx.save();
  bgCtx.globalAlpha = 1;
  bgCtx.filter = "none";
  bgCtx.drawImage(bgFillCanvas, 0, 0, w, h);

  // Soften ONLY never-seen occluded holes so real background pixels stay razor sharp
  if (hasAnyHole) {
    bgHoleMaskCtx.putImageData(holeImg, 0, 0);

    bgBlurCtx.save();
    if (supportsCanvasFilter) {
      const pad = BG_HOLE_BLUR_PX * 2;
      bgBlurCtx.filter = `blur(${BG_HOLE_BLUR_PX}px)`;
      bgBlurCtx.drawImage(bgFillCanvas, -pad, -pad, w + pad * 2, h + pad * 2);
      bgBlurCtx.filter = "none";
    } else {
      const bw = Math.max(24, Math.round(w * 0.08));
      const bh = Math.max(14, Math.round(h * 0.08));
      blurCanvas.width = bw;
      blurCanvas.height = bh;
      blurCtx.drawImage(bgFillCanvas, 0, 0, bw, bh);
      bgBlurCtx.imageSmoothingEnabled = true;
      bgBlurCtx.imageSmoothingQuality = "high";
      bgBlurCtx.drawImage(blurCanvas, 0, 0, w, h);
    }
    bgBlurCtx.restore();

    // Softly feather the hole seam itself so transition from real pixel -> fill is invisible
    bgTempCtx.save();
    bgTempCtx.clearRect(0, 0, w, h);
    bgTempCtx.globalCompositeOperation = "source-over";
    if (supportsCanvasFilter) {
      bgTempCtx.filter = "blur(6px)";
      bgTempCtx.drawImage(bgHoleMaskCanvas, 0, 0, w, h);
      bgTempCtx.filter = "none";
    } else {
      bgTempCtx.drawImage(bgHoleMaskCanvas, 0, 0, w, h);
    }
    bgTempCtx.globalCompositeOperation = "source-in";
    bgTempCtx.drawImage(bgBlurCanvas, 0, 0, w, h);
    bgTempCtx.restore();

    bgCtx.drawImage(bgTempCanvas, 0, 0, w, h);
  }
  bgCtx.restore();

  bgHasCanvas = true;
  bgDirty = false;
  bgLastRebuildSec = nowSec;
}

function detectGesture(nowSec, tsMs) {
  const w = rawCanvas.width;
  const h = rawCanvas.height;

  // 1. Face detection with brief caching so hand crossing face won't drop the zone
  let foreheadZone = null;
  const faceResult = faceDetector.detectForVideo(rawCanvas, tsMs);
  if (faceResult.detections && faceResult.detections.length > 0) {
    const best = faceResult.detections.reduce((a, b) =>
      a.boundingBox.width * a.boundingBox.height >= b.boundingBox.width * b.boundingBox.height
        ? a
        : b
    );
    let eyeY = null;
    if (best.keypoints && best.keypoints.length >= 2) {
      eyeY = ((best.keypoints[0].y + best.keypoints[1].y) * 0.5) * h;
    }
    foreheadZone = computeForeheadZone(best.boundingBox, w, h, eyeY);
    lastForeheadZone = foreheadZone;
    lastFaceTime = nowSec;
  } else if (lastForeheadZone && nowSec - lastFaceTime <= FACE_CACHE_SEC) {
    foreheadZone = lastForeheadZone;
  }

  // 2. Hand landmarks (supports either hand, runs on raw frame so reappear works while vanished!)
  const handResult = handLandmarker.detectForVideo(rawCanvas, tsMs);
  let poseMatched = false;
  let nearForehead = false;
  let fingertipCenter = null;
  const handsPx = [];

  if (handResult.landmarks && handResult.landmarks.length > 0) {
    for (const lms of handResult.landmarks) {
      const pts = lms.map((lm) => ({ x: lm.x * w, y: lm.y * h }));
      handsPx.push(pts);

      if (isTwoFingersPose(pts)) {
        poseMatched = true;
        const center = {
          x: (pts[INDEX_TIP].x + pts[MIDDLE_TIP].x) * 0.5,
          y: (pts[INDEX_TIP].y + pts[MIDDLE_TIP].y) * 0.5,
        };
        fingertipCenter = center;
        if (foreheadZone && pointInZone(center, foreheadZone)) {
          nearForehead = true;
          break;
        }
      }
    }
  }

  const active = poseMatched && nearForehead;
  const hold = holdTracker.update(active, nowSec);

  return {
    poseMatched,
    nearForehead,
    active,
    progress: hold.progress,
    triggered: hold.triggered,
    foreheadZone,
    fingertipCenter,
    handsPx,
  };
}

function drawBackgroundLayer(srcCanvas, w, h) {
  outCtx.save();
  outCtx.globalAlpha = 1;

  if (!blurBackground || blurAmount <= 0) {
    outCtx.filter = "none";
    outCtx.drawImage(srcCanvas, 0, 0, w, h);
    outCtx.restore();
    return;
  }

  if (supportsCanvasFilter) {
    const pad = blurAmount * 2;
    outCtx.filter = `blur(${blurAmount}px)`;
    outCtx.drawImage(srcCanvas, -pad, -pad, w + pad * 2, h + pad * 2);
    outCtx.filter = "none";
  } else {
    const scale = Math.max(0.06, 1 / (1 + blurAmount * 0.45));
    const bw = Math.max(16, Math.round(w * scale));
    const bh = Math.max(16, Math.round(h * scale));
    if (blurCanvas.width !== bw || blurCanvas.height !== bh) {
      blurCanvas.width = bw;
      blurCanvas.height = bh;
    }
    blurCtx.imageSmoothingEnabled = true;
    blurCtx.drawImage(srcCanvas, 0, 0, bw, bh);
    outCtx.imageSmoothingEnabled = true;
    outCtx.imageSmoothingQuality = "high";
    outCtx.drawImage(blurCanvas, 0, 0, w, h);
  }

  outCtx.restore();
}

function renderFrame(state, easedVis, tsMs, nowSec, gestureActive) {
  const w = rawCanvas.width;
  const h = rawCanvas.height;

  // Decide whether to update the automatically learned background this frame
  const isVisible = state === "visible" && easedVis >= 0.999;
  const isWarmup = learnFrameCount < BG_WARMUP_FRAMES;
  const shouldLearn =
    isVisible &&
    !gestureActive &&
    (isWarmup || learnFrameCount % BG_LEARN_EVERY_N === 0);

  if (isVisible && !gestureActive) {
    learnFrameCount += 1;
  }

  // Case 1: Fully visible
  if (isVisible) {
    const needCutout = blurBackground;
    let cutoutOk = false;
    if (needCutout || shouldLearn) {
      cutoutOk = runSegmentation(tsMs, w, h, needCutout, shouldLearn);
    }

    if (!blurBackground) {
      outCtx.drawImage(rawCanvas, 0, 0, w, h);
    } else {
      drawBackgroundLayer(rawCanvas, w, h);
      if (cutoutOk) {
        outCtx.save();
        outCtx.globalAlpha = 1;
        outCtx.drawImage(personCanvas, 0, 0, w, h);
        outCtx.restore();
      } else {
        outCtx.drawImage(rawCanvas, 0, 0, w, h);
      }
    }
    return;
  }

  // Ensure learned background canvas is freshly built before drawing vanished/fading frame
  if (!bgHasCanvas || (bgDirty && nowSec - bgLastRebuildSec > 0.25)) {
    rebuildBackgroundCanvas(w, h, nowSec);
  }

  // Case 2: Fully vanished — show clean learned background only
  if (easedVis <= 0.001) {
    drawBackgroundLayer(bgCanvas, w, h);
    return;
  }

  // Case 3: Smooth dissolve transition between live person and learned background
  const cutoutOk = runSegmentation(tsMs, w, h, true, false);
  if (!cutoutOk) {
    drawBackgroundLayer(rawCanvas, w, h);
    return;
  }

  drawBackgroundLayer(bgCanvas, w, h);
  outCtx.save();
  outCtx.globalAlpha = easedVis;
  outCtx.drawImage(personCanvas, 0, 0, w, h);
  outCtx.restore();
}

function drawHoldRing(gesture) {
  if (gesture.progress <= 0) return;

  const center =
    gesture.fingertipCenter ||
    (gesture.foreheadZone
      ? {
          x: (gesture.foreheadZone.x1 + gesture.foreheadZone.x2) * 0.5,
          y: (gesture.foreheadZone.y1 + gesture.foreheadZone.y2) * 0.5,
        }
      : { x: outputCanvas.width * 0.5, y: outputCanvas.height * 0.28 });

  const radius = Math.max(28, Math.round(outputCanvas.width * 0.028));
  const startAngle = -Math.PI / 2;
  const endAngle = startAngle + Math.PI * 2 * Math.min(1, gesture.progress);

  outCtx.save();
  outCtx.beginPath();
  outCtx.arc(center.x, center.y, radius, 0, Math.PI * 2);
  outCtx.strokeStyle = "rgba(10, 12, 18, 0.72)";
  outCtx.lineWidth = 8;
  outCtx.stroke();

  outCtx.beginPath();
  outCtx.arc(center.x, center.y, radius, startAngle, endAngle);
  outCtx.strokeStyle = "#52d6ff";
  outCtx.lineWidth = 5;
  outCtx.lineCap = "round";
  outCtx.stroke();
  outCtx.restore();
}

function drawDebugOverlay(gesture) {
  outCtx.save();
  if (gesture.foreheadZone) {
    const z = gesture.foreheadZone;
    const color = gesture.nearForehead ? "#55e28d" : "#ffd166";
    outCtx.strokeStyle = color;
    outCtx.lineWidth = 2.5;
    outCtx.strokeRect(z.x1, z.y1, z.x2 - z.x1, z.y2 - z.y1);
    outCtx.fillStyle = color;
    outCtx.font = "600 14px system-ui, sans-serif";
    outCtx.fillText("forehead zone", z.x1 + 4, Math.max(18, z.y1 - 8));
  }

  for (const pts of gesture.handsPx) {
    outCtx.strokeStyle = "rgba(255,255,255,0.75)";
    outCtx.lineWidth = 2;
    for (const [a, b] of HAND_CONNECTIONS) {
      outCtx.beginPath();
      outCtx.moveTo(pts[a].x, pts[a].y);
      outCtx.lineTo(pts[b].x, pts[b].y);
      outCtx.stroke();
    }
    for (const pt of pts) {
      outCtx.beginPath();
      outCtx.arc(pt.x, pt.y, 3.5, 0, Math.PI * 2);
      outCtx.fillStyle = "#52d6ff";
      outCtx.fill();
    }
  }

  if (gesture.fingertipCenter) {
    outCtx.beginPath();
    outCtx.arc(gesture.fingertipCenter.x, gesture.fingertipCenter.y, 8, 0, Math.PI * 2);
    outCtx.fillStyle = gesture.nearForehead ? "#55e28d" : "#ffd166";
    outCtx.fill();
  }

  // Show % of background directly observed (without you covering it)
  if (bgKnown && bgKnown.length > 0) {
    const pct = Math.round((bgKnownCount / bgKnown.length) * 100);
    outCtx.fillStyle = "rgba(0,0,0,0.6)";
    outCtx.fillRect(16, 62, 195, 28);
    outCtx.fillStyle = "#52d6ff";
    outCtx.font = "600 13px system-ui, sans-serif";
    outCtx.fillText(`BG learned: ${pct}% clean`, 26, 81);
  }
  outCtx.restore();
}

function updateStatusBadge(state) {
  if (state === "vanished") {
    setStatus("vanished", "Vanished");
  } else if (state === "vanishing") {
    setStatus("vanishing", "Vanishing...");
  } else if (state === "appearing") {
    setStatus("appearing", "Appearing...");
  } else {
    setStatus("visible", "Visible");
  }
}

function loop() {
  if (!running) return;

  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    syncCanvasSizes();

    const nowSec = performance.now() / 1000;
    const dt = Math.max(0.0001, nowSec - prevFrameSec);
    prevFrameSec = nowSec;
    smoothedFps = smoothedFps > 0 ? smoothedFps * 0.9 + (1 / dt) * 0.1 : 1 / dt;
    fpsBadge.textContent = `${smoothedFps.toFixed(0)} FPS`;

    const w = rawCanvas.width;
    const h = rawCanvas.height;

    // Draw raw (optionally mirrored) webcam frame
    rawCtx.save();
    if (mirror) {
      rawCtx.translate(w, 0);
      rawCtx.scale(-1, 1);
    }
    rawCtx.drawImage(video, 0, 0, w, h);
    rawCtx.restore();

    const tsMs = nextTimestampMs(nowSec);

    // Always detect gesture on the RAW frame so the same action works while vanished
    const gesture = detectGesture(nowSec, tsMs);
    if (gesture.triggered) {
      toggleVanishNow(nowSec);
    }

    const { state, eased } = stateMachine.update(nowSec);
    renderFrame(state, eased, tsMs, nowSec, gesture.active || gesture.progress > 0);

    if (showDebug) {
      drawDebugOverlay(gesture);
    }
    drawHoldRing(gesture);
    updateStatusBadge(state);
  }

  rafId = requestAnimationFrame(loop);
}

function applyHudVisibility() {
  hudTop.classList.toggle("hidden", !showHud);
  hudBottom.classList.toggle("hidden", !showHud || !running);
  hudToggle.checked = showHud;
}

function toggleFullscreen() {
  if (!document.fullscreenElement) {
    stage.requestFullscreen?.().catch(() => {});
  } else {
    document.exitFullscreen?.().catch(() => {});
  }
}

function toggleVanishNow(nowSec = performance.now() / 1000) {
  if (!stateMachine.isVanishedOrVanishing && bgDirty) {
    rebuildBackgroundCanvas(rawCanvas.width, rawCanvas.height, nowSec);
  }
  stateMachine.toggle(nowSec);
  playTeleportSound(stateMachine.isVanishedOrVanishing);
}

function setSoundEnabled(enabled) {
  soundEnabled = Boolean(enabled);
  soundToggle.checked = soundEnabled;
  soundVolumeInput.disabled = !soundEnabled;
  soundBtn.classList.toggle("active", soundEnabled);
  soundBtn.classList.toggle("ghost", !soundEnabled);
}

function setBlurEnabled(enabled) {
  blurBackground = Boolean(enabled);
  blurToggle.checked = blurBackground;
  blurStrengthInput.disabled = !blurBackground;
  blurBtn.classList.toggle("active", blurBackground);
  if (!blurBackground) {
    prevMask = null;
  }
}

// UI event bindings
startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  try {
    ensureAudioContext();
    await startCamera();
    await initModels();
    startOverlay.classList.add("hidden");
    hudBottom.classList.remove("hidden");
    running = true;
    prevFrameSec = performance.now() / 1000;
    applyHudVisibility();
    loop();
  } catch (err) {
    console.error(err);
    startNote.classList.add("error");
    startNote.textContent = err?.message || "Failed to initialize camera or AI models.";
    setStatus("error", "Error");
    startBtn.disabled = false;
  }
});

toggleVanishBtn.addEventListener("click", () => toggleVanishNow());
resetBtn.addEventListener("click", () => {
  stateMachine.forceVisible();
  holdTracker.reset();
  prevMask = null;
});
resetBgBtn.addEventListener("click", () => {
  stateMachine.forceVisible();
  resetLearnedBackground();
});
soundBtn.addEventListener("click", () => {
  setSoundEnabled(!soundEnabled);
});
blurBtn.addEventListener("click", () => {
  setBlurEnabled(!blurBackground);
});
debugBtn.addEventListener("click", () => {
  showDebug = !showDebug;
  debugToggle.checked = showDebug;
  debugBtn.classList.toggle("active", showDebug);
});
fullscreenBtn.addEventListener("click", toggleFullscreen);

settingsToggleBtn.addEventListener("click", () => {
  settingsPanel.classList.toggle("hidden");
});
settingsCloseBtn.addEventListener("click", () => {
  settingsPanel.classList.add("hidden");
});

cameraSelect.addEventListener("change", async () => {
  if (!cameraSelect.value) return;
  try {
    await startCamera(cameraSelect.value);
  } catch (err) {
    console.error(err);
  }
});

fadeDurationInput.addEventListener("input", () => {
  const val = parseFloat(fadeDurationInput.value);
  stateMachine.durationSeconds = val;
  fadeDurationOut.textContent = `${val.toFixed(2)}s`;
});

holdTimeInput.addEventListener("input", () => {
  const val = parseFloat(holdTimeInput.value);
  holdTracker.holdSeconds = val;
  holdTimeOut.textContent = `${val.toFixed(2)}s`;
});

soundToggle.addEventListener("change", () => {
  setSoundEnabled(soundToggle.checked);
});

soundVolumeInput.addEventListener("input", () => {
  const pct = parseInt(soundVolumeInput.value, 10);
  soundVolume = pct / 100;
  soundVolumeOut.textContent = `${pct}%`;
});

blurToggle.addEventListener("change", () => {
  setBlurEnabled(blurToggle.checked);
});

blurStrengthInput.addEventListener("input", () => {
  blurAmount = parseInt(blurStrengthInput.value, 10);
  blurStrengthOut.textContent = `${blurAmount}px`;
});

mirrorToggle.addEventListener("change", () => {
  mirror = mirrorToggle.checked;
  resetLearnedBackground();
});

debugToggle.addEventListener("change", () => {
  showDebug = debugToggle.checked;
  debugBtn.classList.toggle("active", showDebug);
});

hudToggle.addEventListener("change", () => {
  showHud = hudToggle.checked;
  applyHudVisibility();
});

window.addEventListener("keydown", (e) => {
  if (!running) return;
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;

  const key = e.key.toLowerCase();
  if (key === "v") {
    toggleVanishNow();
  } else if (key === "r") {
    stateMachine.forceVisible();
    holdTracker.reset();
    prevMask = null;
  } else if (key === "m") {
    setSoundEnabled(!soundEnabled);
  } else if (key === "l") {
    setBlurEnabled(!blurBackground);
  } else if (key === "d") {
    showDebug = !showDebug;
    debugToggle.checked = showDebug;
    debugBtn.classList.toggle("active", showDebug);
  } else if (key === "h") {
    showHud = !showHud;
    applyHudVisibility();
  } else if (key === "f") {
    toggleFullscreen();
  }
});

// Clean up camera on page unload
window.addEventListener("beforeunload", () => {
  running = false;
  if (rafId) cancelAnimationFrame(rafId);
  mediaStream?.getTracks().forEach((t) => t.stop());
  handLandmarker?.close?.();
  faceDetector?.close?.();
  imageSegmenter?.close?.();
  audioCtx?.close?.().catch?.(() => {});
});

setStatus("loading", "Ready");
