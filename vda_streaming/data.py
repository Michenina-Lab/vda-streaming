"""Bonn and TUM RGB-D datasets: download, frame/depth association, clip sampling.

TUM RGB-D uses exactly the same file format as Bonn (timestamped PNGs, depth
factor 5000), so the same loader serves both. We never train on TUM: it is our
cross-dataset test set.

Bonn is one of the five video benchmarks of the paper (Table 1). It is freely
downloadable, its ground truth is real Kinect depth, and it has more than twenty
sequences, so we can train on some sequences and evaluate on others.
Depth PNGs store millimetres x 5 (factor 5000), as in the official benchmark.
"""

from __future__ import annotations

import random
import shutil
import tarfile
import subprocess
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

TUM_URLS = [
    "https://cvg.cit.tum.de/rgbd/dataset/freiburg{fr}/rgbd_dataset_freiburg{fr}_{name}.tgz",
    "https://vision.in.tum.de/rgbd/dataset/freiburg{fr}/rgbd_dataset_freiburg{fr}_{name}.tgz",
]
TUM_PAGE = "https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download"
# Cross-dataset evaluation: 4 static scenes with a moving camera (fr1) and 2 from
# another Kinect (fr3), one of them with people walking. Each has >= 600 frames.
TUM_SEQUENCES = ["fr1_desk", "fr1_xyz", "fr1_room", "fr1_360", "fr3_walking_xyz", "fr3_sitting_xyz"]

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


USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"


def _fetch(url: str, dest: Path) -> None:
    """Download ``url`` to ``dest`` via a temporary file, so an interrupted download
    never leaves a broken file behind. Tries urllib (browser user agent), then wget."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
    except Exception as err:
        print(f"  urllib failed ({err}); trying wget ...")
        if shutil.which("wget") is None:
            raise
        subprocess.run(["wget", "-q", "-U", USER_AGENT, "-O", str(tmp), url], check=True)
    tmp.replace(dest)


def _check_archive(path: Path, url: str, page: str) -> None:
    if zipfile.is_zipfile(path) or tarfile.is_tarfile(path):
        return
    head = path.read_bytes()[:300].decode("utf-8", "replace")
    size = path.stat().st_size
    path.unlink()
    raise RuntimeError(
        f"{url} did not return an archive ({size} bytes, starts with: {head[:120]!r}). "
        f"The server may be down or blocking automated downloads. Download the file from "
        f"{page} in your browser and upload it to the data folder, then rerun this cell."
    )


def _check_zip(path: Path, url: str) -> None:
    if not zipfile.is_zipfile(path):
        _check_archive(path, url, BONN_PAGE)  # raises with a readable message
        raise RuntimeError(f"{url} returned an archive that is not a zip file.")


def download_tum(names: list[str], root: str | Path = "data/tum") -> dict[str, Path]:
    """Download and extract TUM RGB-D sequences given as ``fr<k>_<name>``."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    out = {}
    for short in names:
        fr, name = short[2], short[4:]
        folder = root / f"rgbd_dataset_freiburg{fr}_{name}"
        if not (folder / "rgb").exists():
            archive = root / f"{folder.name}.tgz"
            if archive.exists() and not tarfile.is_tarfile(archive):
                archive.unlink()
            last_err = None
            for template in TUM_URLS:
                if archive.exists():
                    break
                url = template.format(fr=fr, name=name)
                try:
                    print(f"Downloading TUM {short} ...")
                    _fetch(url, archive)
                    _check_archive(archive, url, TUM_PAGE)
                except Exception as err:  # try the next mirror
                    last_err = err
                    archive.unlink(missing_ok=True)
            if not archive.exists():
                raise RuntimeError(f"Could not download TUM {short}: {last_err}")
            with tarfile.open(archive) as tf:
                tf.extractall(root)
            archive.unlink()
        out[short] = _find_sequence_dir(folder)
    return out


def download_bonn(names: list[str], root: str | Path = "data/bonn") -> dict[str, Path]:
    """Download and unzip Bonn sequences. Returns {name: sequence folder}.

    A zip that is already in ``root`` (e.g. uploaded by hand) is used as is.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in names:
        folder = root / f"rgbd_bonn_{name}"
        if not (folder / "rgb").exists():
            url = BONN_URL.format(name=name)
            zip_path = root / f"rgbd_bonn_{name}.zip"
            if zip_path.exists() and not zipfile.is_zipfile(zip_path):
                zip_path.unlink()  # leftover from an earlier failed download
            if not zip_path.exists():
                print(f"Downloading {name} ...")
                _fetch(url, zip_path)
            _check_zip(zip_path, url)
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


def _official_sort(paths: list[Path]) -> list[Path]:
    """File order used by the official benchmark (``get_sorted_files`` in eval_utils.py)."""
    paths = sorted(paths, key=lambda p: p.name)
    try:
        return sorted(paths, key=lambda p: int(p.name.split(".")[0][-4:]))
    except ValueError:
        return paths


def associate(seq_dir: str | Path, max_dt: float = 0.02, pairing: str = "timestamp") -> list[tuple[Path, Path]]:
    """Pair RGB frames with depth maps.

    ``pairing="timestamp"`` (default): each RGB frame gets the depth map closest
    in time, within ``max_dt`` seconds (file names are timestamps), the standard
    association for TUM-format datasets.
    ``pairing="index"``: the i-th RGB file with the i-th depth file, in the file
    order of the official benchmark script, with no timestamp check.
    """
    assert pairing in ("timestamp", "index"), pairing
    seq_dir = Path(seq_dir)
    rgbs = sorted((seq_dir / "rgb").glob("*.png"))
    depths = sorted((seq_dir / "depth").glob("*.png"))
    if pairing == "index":
        rgbs, depths = _official_sort(rgbs), _official_sort(depths)
        n = min(len(rgbs), len(depths))
        return list(zip(rgbs[:n], depths[:n]))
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


def pairing_offsets(seq_dir: str | Path, max_frames: int = 500) -> dict:
    """How far apart in time the RGB and depth of each pair are, under index pairing.

    Returns the number of RGB and depth files and the time gap |t_rgb - t_depth|
    (seconds) of the first ``max_frames`` index pairs. A large gap means the
    official file-order pairing compares a frame with the depth of another moment.
    """
    seq_dir = Path(seq_dir)
    n_rgb = len(list((seq_dir / "rgb").glob("*.png")))
    n_depth = len(list((seq_dir / "depth").glob("*.png")))
    pairs = associate(seq_dir, pairing="index")[:max_frames]
    gaps = np.array([abs(float(r.stem) - float(d.stem)) for r, d in pairs])
    return {"n_rgb": n_rgb, "n_depth": n_depth, "gaps": gaps}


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


def load_sequence(name: str, seq_dir: str | Path, max_frames: int = 300, start: int = 0,
                  pairing: str = "timestamp") -> Sequence:
    """Load up to ``max_frames`` consecutive frames (the paper evaluates up to 500)."""
    pairs = associate(seq_dir, pairing=pairing)[start : start + max_frames]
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


class LazySequences:
    """Dict-like {video name: Sequence} that loads each video only when it is used.

    500-frame videos take about 0.8 GB each in memory, so holding all eleven
    evaluation videos at once does not fit on every machine. Iterating over
    ``.items()`` loads one video at a time; the most recent one stays cached.
    Names are prefixed with the dataset, e.g. ``"bonn/crowd2"``.
    """

    def __init__(self, dirs: dict[str, Path], max_frames: int, depth_dtype=np.float32,
                 pairing: str = "timestamp"):
        self.dirs, self.max_frames, self.depth_dtype = dict(dirs), max_frames, depth_dtype
        self.pairing = pairing
        self._cache: tuple[str, Sequence] | None = None

    def __getitem__(self, name: str) -> Sequence:
        if self._cache is None or self._cache[0] != name:
            seq = load_sequence(name, self.dirs[name], max_frames=self.max_frames, pairing=self.pairing)
            seq.depths = seq.depths.astype(self.depth_dtype)
            self._cache = (name, seq)
        return self._cache[1]

    def keys(self):
        return list(self.dirs)

    def __iter__(self):
        return iter(self.dirs)

    def __len__(self) -> int:
        return len(self.dirs)

    def __contains__(self, name) -> bool:
        return name in self.dirs

    def items(self):
        for name in self.dirs:
            yield name, self[name]
