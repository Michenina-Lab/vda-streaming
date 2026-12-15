"""Environment setup: official code, checkpoints and device."""

from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path

OFFICIAL_REPO = "https://github.com/DepthAnything/Video-Depth-Anything.git"
# Pinned so that results are reproducible even if the official repo changes.
OFFICIAL_COMMIT = "4f5ae23172ba60fd7bc11ef671cca678842c7072"

WEIGHT_URLS = {
    "vits": "https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth",
    "vitb": "https://huggingface.co/depth-anything/Video-Depth-Anything-Base/resolve/main/video_depth_anything_vitb.pth",
    "vitl": "https://huggingface.co/depth-anything/Video-Depth-Anything-Large/resolve/main/video_depth_anything_vitl.pth",
}

MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}


def setup_official_repo(dest: str | Path = "third_party/Video-Depth-Anything") -> Path:
    """Clone the official repository at the pinned commit and add it to ``sys.path``."""
    dest = Path(dest).resolve()
    if not (dest / "video_depth_anything").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", OFFICIAL_REPO, str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "-q", OFFICIAL_COMMIT], check=True)
    if str(dest) not in sys.path:
        sys.path.insert(0, str(dest))
    return dest


def download_weights(encoder: str = "vits", dest: str | Path = "checkpoints") -> Path:
    """Download a relative-depth checkpoint from Hugging Face (skipped if present)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"video_depth_anything_{encoder}.pth"
    if not path.exists():
        print(f"Downloading {encoder} weights to {path} ...")
        urllib.request.urlretrieve(WEIGHT_URLS[encoder], path)
    return path


def get_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    print("WARNING: no GPU found. Inference will be very slow; enable a GPU runtime.")
    return "cpu"
