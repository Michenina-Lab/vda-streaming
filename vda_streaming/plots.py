"""Small plotting helpers for the notebook."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def show_depth_row(frames, depths: dict[str, np.ndarray], idx: list[int], cmap: str = "Spectral_r"):
    """One row per frame index: RGB, then one panel per method (relative disparity)."""
    cols = 1 + len(depths)
    fig, axes = plt.subplots(len(idx), cols, figsize=(3 * cols, 2.4 * len(idx)), squeeze=False)
    for r, i in enumerate(idx):
        axes[r, 0].imshow(frames[i]); axes[r, 0].set_title(f"frame {i}")
        for c, (name, d) in enumerate(depths.items(), start=1):
            lo, hi = np.percentile(d, [2, 98])  # same colour range for all frames of a method
            axes[r, c].imshow(d[i], cmap=cmap, vmin=lo, vmax=hi); axes[r, c].set_title(name)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    return fig


def per_frame_curve(results: dict[str, dict], metric: str = "absrel", smooth: int = 15, title: str = ""):
    """Per-frame metric vs frame index (moving average), one line per method."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for name, res in results.items():
        y = res[metric]
        k = np.ones(smooth) / smooth
        ax.plot(np.convolve(np.nan_to_num(y, nan=np.nanmean(y)), k, mode="valid"), label=name)
    ax.set_xlabel("frame index"); ax.set_ylabel(metric); ax.set_title(title); ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def interval_plot(rows: dict[str, tuple[float, float, float]], xlabel: str):
    """Point estimate + CI per comparison; the dashed line marks 'no difference'."""
    fig, ax = plt.subplots(figsize=(6, 0.6 * len(rows) + 1))
    names = list(rows)
    for y, n in enumerate(names):
        m, lo, hi = rows[n]
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", capsize=4, color="black")
    ax.axvline(0, ls="--", color="grey")
    ax.set_yticks(range(len(names)), names); ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def save_comparison_gif(frames: np.ndarray, depths: dict[str, np.ndarray], path, fps: int = 12,
                        width: int = 320, cmap: str = "Spectral_r", step: int = 1) -> None:
    """Side-by-side animation: the RGB video, then one coloured depth panel per method.

    Each method gets one colour range for the whole clip (2nd to 98th percentile of
    its disparity), so flicker shows up as colour changes over time, as in the
    official demos. ``step`` keeps every ``step``-th frame to make the file smaller.
    """
    import cv2
    from PIL import Image

    h0, w0 = frames.shape[1:3]
    height = round(h0 * width / w0)
    colormap = plt.get_cmap(cmap)
    ranges = {k: np.percentile(d, [2, 98]) for k, d in depths.items()}
    label_h = 22

    def panel(img: np.ndarray, title: str) -> np.ndarray:
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        bar = np.full((label_h, width, 3), 255, np.uint8)
        cv2.putText(bar, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        return np.concatenate([bar, img], axis=0)

    images = []
    for i in range(0, len(frames), step):
        row = [panel(frames[i], "input")]
        for name, d in depths.items():
            lo, hi = ranges[name]
            x = np.clip((d[i] - lo) / max(hi - lo, 1e-8), 0, 1)
            row.append(panel((colormap(x)[..., :3] * 255).astype(np.uint8), name))
        images.append(Image.fromarray(np.concatenate(row, axis=1)))
    images[0].save(path, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0, optimize=False)
