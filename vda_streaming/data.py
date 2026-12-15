"""Bonn RGB-D Dynamic dataset: download, frame/depth association, clip sampling.

Bonn is one of the five video benchmarks of the paper (Table 1). It is freely
downloadable, its ground truth is real Kinect depth, and it has 26 sequences,
so we can train on some sequences and evaluate on others.
Depth PNGs store millimetres x 5 (factor 5000), as in the official benchmark.
"""

from __future__ import annotations

import random
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

BONN_URL = "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_{name}.zip"
BONN_PAGE = "https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/index.html"
DEPTH_FACTOR = 5000.0
MIN_DEPTH, MAX_DEPTH = 0.1, 10.0  # evaluation range used by the official benchmark

# The 5 Bonn sequences used for video depth evaluation (DepthCrafter protocol,
# followed by Video Depth Anything). Never train on these.
EVAL_SEQUENCES = ["balloon2", "crowd2", "crowd3", "person_tracking2", "synchronous"]
# Disjoint sequences for the small fine-tuning experiment.
TRAIN_SEQUENCES = [
    "balloon",
    "crowd",
    "person_tracking",
    "moving_nonobstructing_box",
    "placing_nonobstructing_box",
    "removing_nonobstructing_box",
]


def download_bonn(names: list[str], root: str | Path = "data/bonn") -> dict[str, Path]:
    """Download and unzip Bonn sequences. Returns {name: sequence folder}."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in names:
        folder = root / f"rgbd_bonn_{name}"
        if not (folder / "rgb").exists():
            zip_path = root / f"rgbd_bonn_{name}.zip"
            if not zip_path.exists():
                print(f"Downloading {name} ...")
                try:
                    urllib.request.urlretrieve(BONN_URL.format(name=name), zip_path)
                except Exception as err:  # keep the message actionable
                    raise RuntimeError(
                        f"Could not download Bonn sequence '{name}' ({err}). "
                        f"Download it by hand from {BONN_PAGE} and unzip it into {root}."
                    ) from err
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(root)
            zip_path.unlink()
        out[name] = _find_sequence_dir(folder)
    return out


def _find_sequence_dir(folder: Path) -> Path:
    if (folder / "rgb").exists():
        return folder
    hits = [p.parent for p in folder.rglob("rgb") if p.is_dir() and (p.parent / "depth").exists()]
    if not hits:
        raise FileNotFoundError(f"No rgb/ and depth/ folders found under {folder}")
    return hits[0]


def associate(seq_dir: str | Path, max_dt: float = 0.02) -> list[tuple[Path, Path]]:
    """Pair each RGB frame with the depth map closest in time (file names are timestamps)."""
    seq_dir = Path(seq_dir)
    rgbs = sorted((seq_dir / "rgb").glob("*.png"))
    depths = sorted((seq_dir / "depth").glob("*.png"))
    try:
        d_t = np.array([float(p.stem) for p in depths])
        pairs = []
        for p in rgbs:
            j = int(np.argmin(np.abs(d_t - float(p.stem))))
            if abs(d_t[j] - float(p.stem)) <= max_dt:
                pairs.append((p, depths[j]))
        return pairs
    except ValueError:  # names are not timestamps: fall back to index pairing like the official script
        n = min(len(rgbs), len(depths))
        return list(zip(rgbs[:n], depths[:n]))


def read_rgb(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def read_depth(path: Path) -> np.ndarray:
    """Depth in metres; 0 marks missing values."""
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32) / DEPTH_FACTOR


@dataclass
class Sequence:
    name: str
    frames: np.ndarray  # (T, H, W, 3) uint8 RGB
    depths: np.ndarray  # (T, H, W) float32 metres, 0 = invalid


def load_sequence(name: str, seq_dir: str | Path, max_frames: int = 300, start: int = 0) -> Sequence:
    """Load up to ``max_frames`` consecutive frames (the paper evaluates up to 500)."""
    pairs = associate(seq_dir)[start : start + max_frames]
    frames = np.stack([read_rgb(r) for r, _ in pairs])
    depths = np.stack([read_depth(d) for _, d in pairs])
    return Sequence(name, frames, depths)


class BonnClipDataset:
    """Random clips of ``clip_len`` consecutive frames for fine-tuning.

    Each item is resized (short side ``size``) and randomly cropped to a square,
    and returns ImageNet-normalised images, ground-truth disparity (1/depth) and
    a validity mask, which is what the official ``VideoDepthLoss`` expects.
    """

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, seq_dirs: list[str | Path], clip_len: int = 16, size: int = 280,
                 stride: int = 1, length: int = 10_000, seed: int = 0):
        assert size % 14 == 0, "size must be a multiple of the ViT patch size (14)"
        self.seqs = [associate(d) for d in seq_dirs]
        self.seqs = [s for s in self.seqs if len(s) >= clip_len * stride]
        if not self.seqs:
            raise ValueError("No sequence is long enough for the requested clip length.")
        self.clip_len, self.size, self.stride, self.length = clip_len, size, stride, length
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, _):
        import torch

        pairs = self.rng.choice(self.seqs)
        start = self.rng.randrange(0, len(pairs) - self.clip_len * self.stride + 1)
        clip = pairs[start : start + self.clip_len * self.stride : self.stride]
        h, w = read_depth(clip[0][1]).shape
        scale = self.size / min(h, w)
        nh, nw = max(self.size, round(h * scale)), max(self.size, round(w * scale))
        y0 = self.rng.randrange(0, nh - self.size + 1)
        x0 = self.rng.randrange(0, nw - self.size + 1)
        flip = self.rng.random() < 0.5

        imgs, disps, masks = [], [], []
        for rgb_p, d_p in clip:
            img = cv2.resize(read_rgb(rgb_p), (nw, nh), interpolation=cv2.INTER_CUBIC)
            dep = cv2.resize(read_depth(d_p), (nw, nh), interpolation=cv2.INTER_NEAREST)
            img = img[y0 : y0 + self.size, x0 : x0 + self.size]
            dep = dep[y0 : y0 + self.size, x0 : x0 + self.size]
            if flip:
                img, dep = img[:, ::-1], dep[:, ::-1]
            mask = (dep > MIN_DEPTH) & (dep < MAX_DEPTH)
            disp = np.where(mask, 1.0 / np.maximum(dep, 1e-6), 0.0)
            imgs.append(((img.astype(np.float32) / 255.0 - self.MEAN) / self.STD).transpose(2, 0, 1))
            disps.append(disp)
            masks.append(mask)
        return (
            torch.from_numpy(np.ascontiguousarray(np.stack(imgs))).float(),
            torch.from_numpy(np.ascontiguousarray(np.stack(disps))).float(),
            torch.from_numpy(np.ascontiguousarray(np.stack(masks))),
        )
