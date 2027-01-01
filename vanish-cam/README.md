# VanishCam

A live webcam app inspired by [Nicovic17/vanish_webcam](https://github.com/Nicovic17/vanish_webcam) that runs **directly in any modern browser** and deploys online in minutes — no unsigned Windows DLLs, no backend server, and 100% private (all video stays on your device).

Hold your **index and middle fingers straight and together at your forehead** to smoothly fade/dissolve into your captured empty background. Do the exact same gesture again to smoothly reappear.

---

## Try Locally (Instant, Zero Install)

Double-click **`start_web.bat`** (uses Python's built-in HTTP server — no `pip` or MediaPipe DLLs needed), or run:

```powershell
cd C:\Users\USER\Downloads\vanish-cam
python -m http.server 8000
```

Then open `http://localhost:8000` in Chrome or Edge.

> Opening `index.html` via `file://` won't work because browsers block ES modules and webcam permissions without `http://localhost` or `https://`.

---

## Deploy Online (Free HTTPS Hosting)

Browsers require **HTTPS** for live webcam access when hosted online — all three options below provide free HTTPS automatically:

### Option 1: GitHub Pages (Included Workflow)
1. Push this folder to a GitHub repository on the `main` branch.
2. Go to **Settings → Pages → Build and deployment → Source** and pick **GitHub Actions**.
3. The included `.github/workflows/deploy-pages.yml` automatically deploys your live HTTPS URL on every push!

### Option 2: Netlify (Drag & Drop)
1. Go to [app.netlify.com/drop](https://app.netlify.com/drop).
2. Drag the `vanish-cam` folder into the browser (uses the included `netlify.toml`).
3. You'll get a live HTTPS URL in seconds.

### Option 3: Vercel / Cloudflare Pages
Connect your GitHub repository with:
- **Framework preset:** None / Other
- **Build command:** *(empty)*
- **Output directory:** `.` (root)

---

## How to Use

1. Click **Enable Camera** and allow webcam access.
2. That's it! VanishCam **automatically learns your background** while ignoring you (with a safety margin around your silhouette so you never leave a ghost, and seamless hole-filling for any spot still behind you).
3. **Vanish:** Hold **two fingers together against your forehead** until the blue progress ring fills (~0.70 s). You smoothly dissolve away to show the background only.
4. **Restore Live Webcam:** Do the **exact same two-fingers-to-forehead gesture** again to smoothly fade back in.

### Controls & Shortcuts

| Key | Action |
| --- | --- |
| `V` | Manually toggle vanish / reappear |
| `R` | Restore live view immediately |
| `M` | Mute / unmute vanish & reappear sound effects (default: ON) |
| `L` | Toggle background blur on/off (default: OFF) |
| `D` | Toggle debug overlay (forehead zone, hand landmarks & `%` clean BG learned) |
| `H` | Toggle HUD overlays |
| `F` | Toggle fullscreen |

Use the **Settings** button (gear icon) to switch cameras, tune **Fade Duration**, **Gesture Hold Time**, **Background Blur / Blur Strength**, toggle mirroring, or click **Re-learn Background** if you move to a new room.

---

## Web Files (Used for Online Deployment)

- `index.html` — App shell & UI
- `styles.css` — Responsive dark glassmorphic styling
- `gesture.js` — Scale-invariant two-fingers-to-forehead detector, hold tracker, easing, and state machine
- `app.js` — Webcam loop, MediaPipe Tasks Vision (`@mediapipe/tasks-vision@0.10.21`), GPU-accelerated smooth fade compositing, and HUD
- `start_web.bat` — Instant local browser launcher
- `netlify.toml` — Netlify static hosting config with `camera=(self)` header
- `.github/workflows/deploy-pages.yml` — Automated GitHub Pages deployment

---

## Optional Python Desktop Version

The original Python scripts (`main.py`, `gesture_detector.py`, `effects.py`, `background_manager.py`, `model_manager.py`, `config.py`, `setup_and_run.bat`) are also still in this folder.

> **Windows 11 Smart App Control Note:** MediaPipe `0.10.30+` ships an unsigned `libmediapipe.dll` that Windows 11 Smart App Control blocks with error `0xc0e90002`. To run the Python version locally without disabling Smart App Control, use **Python 3.11** with `pip install "numpy<2" mediapipe==0.10.21 opencv-python` — or just use the **Web App** above, which avoids Windows DLLs completely.
