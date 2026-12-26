"""Evaluation: global scale-and-shift alignment, per-frame metrics, paired bootstrap.

Follows the official benchmark (benchmark/eval/eval.py): one least-squares scale
and shift per *video*, fitted in disparity space on valid pixels, then AbsRel and
delta1 in depth space. We keep per-frame values so that two methods can be
compared frame by frame (paired comparison) instead of through one mean each.
"""

from __future__ import annotations

import numpy as np

from .data import MAX_DEPTH, MIN_DEPTH


def valid_mask(gt: np.ndarray, min_depth: float = MIN_DEPTH, max_depth: float = MAX_DEPTH) -> np.ndarray:
    return (gt > min_depth) & (gt < max_depth)


def align_video(pred_disp: np.ndarray, gt_depth: np.ndarray, max_depth: float = MAX_DEPTH):
    """One scale s and shift t for the whole video: min sum (s*pred + t - 1/gt)^2."""
    mask = valid_mask(gt_depth, max_depth=max_depth)
    p = np.clip(pred_disp, 1e-3, None)[mask].astype(np.float64)
    g = 1.0 / gt_depth[mask].astype(np.float64)
    A = np.stack([p, np.ones_like(p)], axis=1)
    (s, t), *_ = np.linalg.lstsq(A, g, rcond=None)
    aligned = np.clip(s * np.clip(pred_disp, 1e-3, None) + t, 1e-3, None)
    depth = np.clip(1.0 / aligned, 1e-3, max_depth)
    return depth.astype(np.float32), mask, (float(s), float(t))


def per_frame_metrics(pred_depth: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """AbsRel and delta1 for every frame (frames with no valid pixel get NaN)."""
    n = mask.sum(axis=(1, 2)).astype(np.float64)
    safe_gt = np.where(mask, gt, 1.0)
    absrel = np.where(mask, np.abs(pred_depth - gt) / safe_gt, 0).sum(axis=(1, 2))
    ratio = np.maximum(pred_depth / safe_gt, safe_gt / np.maximum(pred_depth, 1e-6))
    delta1 = np.where(mask, ratio < 1.25, False).sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"absrel": np.where(n > 0, absrel / n, np.nan), "delta1": np.where(n > 0, delta1 / n, np.nan)}


def temporal_change_error(pred_depth: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per consecutive pair: mean |(d[t+1]-d[t]) - (g[t+1]-g[t])| / g[t] over pixels valid in both.

    A simple flicker measure in the spirit of the TGM loss. It is NOT the paper's
    TAE (which reprojects with camera poses); report it as a proxy.
    """
    m = mask[1:] & mask[:-1]
    n = m.sum(axis=(1, 2)).astype(np.float64)
    safe = np.where(m, gt[:-1], 1.0)
    err = np.where(m, np.abs((pred_depth[1:] - pred_depth[:-1]) - (gt[1:] - gt[:-1])) / safe, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, err.sum(axis=(1, 2)) / n, np.nan)


def evaluate(pred_disp: np.ndarray, gt_depth: np.ndarray) -> dict:
    """Everything for one video: per-frame arrays plus their means and the fitted (s, t)."""
    depth, mask, st = align_video(pred_disp, gt_depth)
    out = per_frame_metrics(depth, gt_depth, mask)
    out["tce"] = temporal_change_error(depth, gt_depth, mask)
    out["mean"] = {k: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan") for k, v in out.items()}
    out["scale_shift"] = st
    return out


def block_bootstrap_mean(series: list[np.ndarray], block: int = 32, n_boot: int = 2000,
                         seed: int = 0, ci: float = 0.95) -> tuple[float, float, float]:
    """Mean of per-frame values pooled over videos, with a moving-block bootstrap CI.

    Consecutive frames are strongly correlated, so resampling single frames would
    give intervals that are far too narrow. We resample blocks of ``block``
    consecutive frames within each video instead.
    Pass per-frame *differences* between two methods to get a paired comparison.
    """
    rng = np.random.default_rng(seed)
    series = [np.asarray(s, dtype=np.float64)[~np.isnan(s)] for s in series]
    point = float(np.mean(np.concatenate(series)))
    stats = np.empty(n_boot)
    for b in range(n_boot):
        parts = []
        for s in series:
            L = min(block, len(s))
            n_blocks = int(np.ceil(len(s) / L))
            starts = rng.integers(0, len(s) - L + 1, size=n_blocks)
            parts.append(np.concatenate([s[i : i + L] for i in starts])[: len(s)])
        stats[b] = np.mean(np.concatenate(parts))
    lo, hi = np.quantile(stats, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return point, float(lo), float(hi)


def paired_comparison(results_a: dict[str, dict], results_b: dict[str, dict], metric: str = "absrel",
                      dataset: str | None = None, **kw) -> tuple[float, float, float]:
    """Mean of (B - A) per frame over all shared videos, with a block-bootstrap CI.

    ``results_x`` maps video name -> output of ``evaluate``. ``dataset`` keeps
    only videos named ``"<dataset>/..."``. If the interval excludes 0, the
    difference is unlikely to be noise from this sample of frames.
    """
    names = sorted(n for n in set(results_a) & set(results_b)
                   if dataset is None or n.startswith(dataset + "/"))
    if not names:
        raise ValueError(f"No shared videos for dataset={dataset!r}")
    diffs = [results_b[n][metric] - results_a[n][metric] for n in names]
    return block_bootstrap_mean(diffs, **kw)


def video_average(per_video: dict[str, dict], metric: str = "absrel", dataset: str | None = None) -> float:
    """Official benchmark averaging: the mean over videos of each video's mean.

    ``summary_table`` instead pools all frames of all videos; the two agree when
    every video has the same number of frames.
    """
    vals = [r["mean"][metric] for n, r in per_video.items() if dataset is None or n.startswith(dataset + "/")]
    return float(np.mean(vals))


def evaluate_per_image(pred_disp: np.ndarray, gt_depth: np.ndarray) -> dict:
    """Single-image protocol (Table 2): a separate scale and shift for every frame."""
    rows = [evaluate(pred_disp[i : i + 1], gt_depth[i : i + 1]) for i in range(len(pred_disp))]
    out = {k: np.array([r[k][0] for r in rows]) for k in ("absrel", "delta1")}
    out["mean"] = {k: float(np.nanmean(v)) for k, v in out.items()}
    return out


def summary_table(results: dict[str, dict[str, dict]], metrics=("absrel", "delta1", "tce"),
                  by_dataset: bool = True):
    """DataFrame: one row per method, mean of each metric over all frames of all videos.

    With ``by_dataset`` and video names like ``"bonn/crowd2"``, columns are split
    per dataset (``bonn absrel``, ``tum absrel``, ...).
    """
    import pandas as pd

    rows = {}
    for method, per_video in results.items():
        groups = {"all": list(per_video)}
        if by_dataset and all("/" in n for n in per_video):
            groups = {}
            for n in per_video:
                groups.setdefault(n.split("/")[0], []).append(n)
        row = {}
        for g, names in sorted(groups.items()):
            for m in metrics:
                if all(m in per_video[n] for n in names):
                    col = m if g == "all" else f"{g} {m}"
                    row[col] = float(np.nanmean(np.concatenate([per_video[n][m] for n in names])))
        rows[method] = row
    return pd.DataFrame(rows).T.round(4)
