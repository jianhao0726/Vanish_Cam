"""Downloads and caches required MediaPipe Tasks model files locally."""

from __future__ import annotations

import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict

import config


def ensure_models(
    models_dir: Path = config.MODELS_DIR,
    model_urls: Dict[str, str] = config.MODEL_URLS,
) -> Dict[str, Path]:
    """Ensure all required model files exist locally and return their paths."""
    models_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    for filename, url in model_urls.items():
        target = models_dir / filename
        if target.exists() and target.stat().st_size > 0:
            paths[filename] = target
            continue

        temp_path = target.with_suffix(target.suffix + ".part")
        print(f"[VanishCam] Downloading {filename} ...")
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                with open(temp_path, "wb") as out_file:
                    shutil.copyfileobj(response, out_file)
            if temp_path.stat().st_size == 0:
                raise RuntimeError(f"Downloaded file for {filename} was empty.")
            temp_path.replace(target)
            print(f"[VanishCam] Saved {target}")
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Failed to download MediaPipe model '{filename}' from {url}.\n"
                f"Check your internet connection or download it manually to: {target}\n"
                f"Details: {exc}"
            ) from exc

        paths[filename] = target

    return paths
