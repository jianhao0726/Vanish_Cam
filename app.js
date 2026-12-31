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

const BG_COUNTDOWN_SEC = 3.0;
const BG_CAPTURE_FRAMES = 1;
const FACE_CACHE_SEC = 1.0;
const MASK_EMA_ALPHA = 0.72;
const MASK_LOW = 0.35;
const MASK_HIGH = 0.65;
const SEG_WIDTH = 320;
const SEG_HEIGHT = 180;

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
const centerBanner = document.getElementById("centerBanner");
const captureFlash = document.getElementById("captureFlash");

const startOverlay = document.getElementById("startOverlay");
const startBtn = document.getElementById("startBtn");
const startNote = document.getElementById("startNote");

const captureBgBtn = document.getElementById("captureBgBtn");
const toggleVanishBtn = document.getElementById("toggleVanishBtn");
const resetBtn = document.getElementById("resetBtn");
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
const blurToggle = document.getElementById("blurToggle");
const blurStrengthInput = document.getElementById("blurStrengthInput");
const blurStrengthOut = document.getElementById("blurStrengthOut");
const mirrorToggle = document.getElementById("mirrorToggle");
const debugToggle = document.getElementById("debugToggle");
const hudToggle = document.getElementById("hudToggle");

// Offscreen canvases for zero-flip mismatch & fast GPU-accelerated blending
const rawCanvas = document.createElement("canvas");
const rawCtx = rawCanvas.getContext("2d");

const bgCanvas = document.createElement("canvas");
const bgCtx = bgCanvas.getContext("2d");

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
let blurBackground = false;
let blurAmount = 12;
let showDebug = false;
let showHud = true;

let hasBackground = false;
let bgMode = "idle"; // "idle" | "countdown" | "capturing"
let bgCountdownStart = 0;
let bgAccum = null; // Float32Array RGB accumulator
let bgFrameCount = 0;

let prevMask = null; // Float32Array for temporal EMA smoothing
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

function setBanner(text) {
  if (!text) {
    centerBanner.classList.add("hidden");
    return;
  }
  centerBanner.textContent = text;
  centerBanner.classList.remove("hidden");
}

function triggerFlash() {
  captureFlash.classList.add("active");
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      captureFlash.classList.remove("active");
    });
  });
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
  lastVideoTime = -1;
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
    personCanvas.width = w;
    personCanvas.height = h;

    // Reset background if camera resolution changed
    hasBackground = false;
    toggleVanishBtn.disabled = true;
    bgAccum = null;
    bgFrameCount = 0;
    prevMask = null;
    stateMachine.forceVisible();
  }
}

function beginBackgroundCapture(skipCountdown = false) {
  if (!running) return;
  stateMachine.forceVisible();
  holdTracker.reset();
  prevMask = null;
  bgAccum = null;
  bgFrameCount = 0;

  if (skipCountdown) {
    bgMode = "capturing";
  } else {
    bgMode = "countdown";
    bgCountdownStart = performance.now() / 1000;
  }
}

function processBackgroundCapture(nowSec) {
  if (bgMode === "idle") return false;

  if (bgMode === "countdown") {
    const remaining = BG_COUNTDOWN_SEC - (nowSec - bgCountdownStart);
    if (remaining > 0) {
      setBanner(`Step out of frame... ${Math.ceil(remaining)}`);
      return true;
    }
    bgMode = "capturing";
  }

  const w = rawCanvas.width;
  const h = rawCanvas.height;

  // Capture a single razor-sharp frame (avoids ghosting/blur from multi-frame averaging)
  if (BG_CAPTURE_FRAMES <= 1) {
    bgCtx.drawImage(rawCanvas, 0, 0, w, h);
    bgAccum = null;
    bgFrameCount = 0;
    bgMode = "idle";
    hasBackground = true;
    toggleVanishBtn.disabled = false;
    setBanner(null);
    triggerFlash();
    return true;
  }

  const frameData = rawCtx.getImageData(0, 0, w, h).data;

  if (!bgAccum || bgAccum.length !== w * h * 3) {
    bgAccum = new Float32Array(w * h * 3);
    bgFrameCount = 0;
  }

  for (let i = 0, p = 0; i < frameData.length; i += 4, p += 3) {
    bgAccum[p] += frameData[i];
    bgAccum[p + 1] += frameData[i + 1];
    bgAccum[p + 2] += frameData[i + 2];
  }
  bgFrameCount += 1;

  const pct = Math.round((bgFrameCount / BG_CAPTURE_FRAMES) * 100);
  setBanner(`Capturing empty background... ${pct}%`);

  if (bgFrameCount >= BG_CAPTURE_FRAMES) {
    const avg = bgCtx.createImageData(w, h);
    const out = avg.data;
    const inv = 1 / bgFrameCount;
    for (let i = 0, p = 0; i < out.length; i += 4, p += 3) {
      out[i] = Math.round(bgAccum[p] * inv);
      out[i + 1] = Math.round(bgAccum[p + 1] * inv);
      out[i + 2] = Math.round(bgAccum[p + 2] * inv);
      out[i + 3] = 255;
    }
    bgCtx.putImageData(avg, 0, 0);
    bgAccum = null;
    bgFrameCount = 0;
    bgMode = "idle";
    hasBackground = true;
    toggleVanishBtn.disabled = false;
    setBanner(null);
    triggerFlash();
  }

  return true;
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

  // 2. Hand landmarks (supports either hand, raw frame so reappear works while vanished!)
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
    // Overscan slightly so blur doesn't darken the frame edges
    const pad = blurAmount * 2;
    outCtx.filter = `blur(${blurAmount}px)`;
    outCtx.drawImage(srcCanvas, -pad, -pad, w + pad * 2, h + pad * 2);
    outCtx.filter = "none";
  } else {
    // Fallback downscale/upscale blur for browsers without ctx.filter support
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

function buildPersonCanvas(w, h, tsMs) {
  // Downscale input for blazing-fast segmentation mask extraction
  segInputCtx.drawImage(rawCanvas, 0, 0, SEG_WIDTH, SEG_HEIGHT);
  const segResult = imageSegmenter.segmentForVideo(segInputCanvas, tsMs);
  const masks = segResult.confidenceMasks;

  if (!masks || masks.length === 0) {
    return false;
  }

  // Single-output selfie_segmenter uses index 0 for person; multi-output uses index 1
  const personMask = masks.length >= 2 ? masks[1] : masks[0];
  const mw = personMask.width;
  const mh = personMask.height;
  const raw = personMask.getAsFloat32Array();
  const len = mw * mh;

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

  // Free WASM mask buffers every frame
  for (const m of masks) m.close();

  // GPU-accelerated person cutout
  personCtx.save();
  personCtx.clearRect(0, 0, w, h);
  personCtx.globalCompositeOperation = "source-over";
  personCtx.imageSmoothingEnabled = true;
  personCtx.imageSmoothingQuality = "high";
  personCtx.drawImage(maskCanvas, 0, 0, w, h);
  personCtx.globalCompositeOperation = "source-in";
  personCtx.drawImage(rawCanvas, 0, 0, w, h);
  personCtx.restore();

  return true;
}

function renderSmoothFade(easedVis, tsMs) {
  const w = rawCanvas.width;
  const h = rawCanvas.height;

  // Fully visible (or no background captured yet)
  if (!hasBackground || easedVis >= 0.999) {
    if (!blurBackground) {
      outCtx.drawImage(rawCanvas, 0, 0, w, h);
      return;
    }
    const ok = buildPersonCanvas(w, h, tsMs);
    drawBackgroundLayer(rawCanvas, w, h);
    if (ok) {
      outCtx.save();
      outCtx.globalAlpha = 1;
      outCtx.drawImage(personCanvas, 0, 0, w, h);
      outCtx.restore();
    } else {
      outCtx.drawImage(rawCanvas, 0, 0, w, h);
    }
    return;
  }

  // Fully vanished
  if (easedVis <= 0.001) {
    drawBackgroundLayer(bgCanvas, w, h);
    return;
  }

  // Smooth dissolve transition: background + (personMask * live) * easedVis
  const ok = buildPersonCanvas(w, h, tsMs);
  if (!ok) {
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
  // Backing ring
  outCtx.beginPath();
  outCtx.arc(center.x, center.y, radius, 0, Math.PI * 2);
  outCtx.strokeStyle = "rgba(10, 12, 18, 0.72)";
  outCtx.lineWidth = 8;
  outCtx.stroke();

  // Progress arc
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
  outCtx.restore();
}

function updateStatusBadge(state) {
  if (!hasBackground) {
    setStatus("nobg", "No background yet");
  } else if (state === "vanished") {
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

    const capturing = processBackgroundCapture(nowSec);
    const tsMs = nextTimestampMs(nowSec);

    let gesture = {
      progress: 0,
      triggered: false,
      foreheadZone: null,
      fingertipCenter: null,
      handsPx: [],
      nearForehead: false,
    };

    if (hasBackground && !capturing) {
      gesture = detectGesture(nowSec, tsMs);
      if (gesture.triggered) {
        stateMachine.toggle(nowSec);
      }
    }

    const { state, eased } = stateMachine.update(nowSec);
    renderSmoothFade(eased, tsMs);

    if (showDebug) {
      drawDebugOverlay(gesture);
    }
    drawHoldRing(gesture);

    if (!capturing) {
      if (!hasBackground && showHud) {
        setBanner("Press SPACE & step out to capture background");
      } else {
        setBanner(null);
      }
    }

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

// UI event bindings
startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  try {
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

captureBgBtn.addEventListener("click", () => beginBackgroundCapture(false));
toggleVanishBtn.addEventListener("click", () => {
  if (hasBackground) stateMachine.toggle(performance.now() / 1000);
});
resetBtn.addEventListener("click", () => {
  stateMachine.forceVisible();
  holdTracker.reset();
  prevMask = null;
});
function setBlurEnabled(enabled) {
  blurBackground = Boolean(enabled);
  blurToggle.checked = blurBackground;
  blurStrengthInput.disabled = !blurBackground;
  blurBtn.classList.toggle("active", blurBackground);
  if (!blurBackground) {
    prevMask = null;
  }
}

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

blurToggle.addEventListener("change", () => {
  setBlurEnabled(blurToggle.checked);
});

blurStrengthInput.addEventListener("input", () => {
  blurAmount = parseInt(blurStrengthInput.value, 10);
  blurStrengthOut.textContent = `${blurAmount}px`;
});

mirrorToggle.addEventListener("change", () => {
  mirror = mirrorToggle.checked;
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
  if (e.code === "Space") {
    e.preventDefault();
    beginBackgroundCapture(false);
  } else if (key === "b") {
    beginBackgroundCapture(true);
  } else if (key === "v") {
    if (hasBackground) stateMachine.toggle(performance.now() / 1000);
  } else if (key === "r") {
    stateMachine.forceVisible();
    holdTracker.reset();
    prevMask = null;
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
});

setStatus("loading", "Ready");
