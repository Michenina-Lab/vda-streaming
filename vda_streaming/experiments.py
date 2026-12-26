"""Run an inference function over several videos and keep only what we need.

Raw predictions are large (300 frames x 480 x 640 floats = 370 MB per video), so
we evaluate right away and keep the predictions of one video for visualisation.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .metrics import evaluate, video_average

# Published numbers we compare against (offline mode, same protocol: up to 500
# frames per video, one scale and shift per video). Paper Table 1, "Ours" rows.
PAPER_TABLE1_BONN = {
    "vits": {"absrel": 0.083, "delta1": 0.950},
    "vitl": {"absrel": 0.071, "delta1": 0.959},
}
# The only published streaming result: the official README, ViT-L on ScanNet
# (offline -> streaming delta1). Different dataset, so context, not a baseline.
README_STREAMING_SCANNET_VITL = {"offline_delta1": 0.926, "streaming_delta1": 0.836}


def paper_comparison(per_video: dict[str, dict], encoder: str):
    """Our re-run of the released offline model on Bonn next to the paper's Table 1."""
    import pandas as pd

    ours = {m: video_average(per_video, m, dataset="bonn") for m in ("absrel", "delta1")}
    paper = PAPER_TABLE1_BONN[encoder]
    return pd.DataFrame({"paper, Table 1": paper, "our re-run": ours,
                         "difference": {m: ours[m] - paper[m] for m in paper}}).T.round(4)


def run_on_sequences(infer: Callable[[np.ndarray], np.ndarray], sequences: dict, keep: str | None = None,
                     evaluator=evaluate, verbose: bool = True):
    """``infer(frames) -> disparity``. Returns ({video: metrics}, predictions of ``keep`` or None)."""
    results, kept = {}, None
    for name, seq in sequences.items():
        t0 = time.time()
        pred = infer(seq.frames)
        results[name] = evaluator(pred, seq.depths)
        if name == keep:
            kept = pred
        if verbose:
            m = results[name]["mean"]
            fps = len(seq.frames) / (time.time() - t0)
            print(f"{name:18s} " + "  ".join(f"{k} {v:.4f}" for k, v in m.items()) + f"  ({fps:.1f} frames/s)")
    return results, kept


def cached_run(results: dict, key: str, infer: Callable[[np.ndarray], np.ndarray], sequences: dict,
               keep: str | None = None, **kw):
    """``run_on_sequences``, unless ``results`` already has ``key`` (loaded from a finished run).

    In that case nothing is evaluated again; only the ``keep`` video is predicted
    (if given), because the figures need its depth maps, which are not saved.
    Returns the same pair as ``run_on_sequences``.
    """
    if key not in results:
        return run_on_sequences(infer, sequences, keep=keep, **kw)
    print(f"{key}: loaded from the finished run")
    return results[key], (infer(sequences[keep].frames) if keep is not None else None)


def average_over_sequences(per_video: dict[str, dict], metrics=("absrel", "delta1", "tce")) -> dict:
    """Per-frame curves averaged across videos (videos are cut to the shortest length)."""
    out = {}
    for m in metrics:
        arrs = [r[m] for r in per_video.values() if m in r]
        n = min(len(a) for a in arrs)
        out[m] = np.nanmean(np.stack([a[:n] for a in arrs]), axis=0)
    return out


def drift_slope(per_video: dict[str, dict], metric: str = "absrel") -> dict[str, float]:
    """Slope of a straight-line fit of the per-frame metric against frame index, per video.

    Positive = error grows over time (drift). Units: metric per 100 frames.
    """
    out = {}
    for name, r in per_video.items():
        y = r[metric]
        x = np.arange(len(y))
        ok = ~np.isnan(y)
        out[name] = float(np.polyfit(x[ok], y[ok], 1)[0] * 100)
    return out


def save_results(obj, path: str | Path = "outputs/results.pkl") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_results(path: str | Path = "outputs/results.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)
