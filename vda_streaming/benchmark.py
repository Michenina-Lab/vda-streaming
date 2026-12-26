"""Speed benchmark: time per frame and peak GPU memory of an inference function."""

from __future__ import annotations

import platform
import time

import numpy as np
import torch


def hardware_info(device: str = "cuda") -> dict:
    """GPU (or CPU) name and library versions, to report next to the timings."""
    from .memory import _STATE

    info = {"device": device, "torch": torch.__version__,
            "encoder_attention": "sdpa" if _STATE["installed"] else "official"}
    if device == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=props.name, gpu_memory_gb=round(props.total_memory / 1024**3, 1),
                    cuda=torch.version.cuda)
    else:
        info.update(cpu=platform.processor() or platform.machine())
    return info


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def benchmark(make_model, infer, frames: np.ndarray, device: str = "cuda", warmup_frames: int = 8,
              repeats: int = 1) -> dict:
    """Time ``infer(model, frames)`` and measure the GPU memory it needs.

    ``make_model()`` builds the model on ``device``; ``infer(model, frames)`` takes
    a (T, H, W, 3) uint8 video and returns T depth maps, like the functions of
    ``inference.py``. The model is built here so that the memory counts only
    this method (its weights plus its activations and cache), not other models
    still loaded in the notebook. A short warm-up call on the first
    ``warmup_frames`` frames is not timed (CUDA picks its kernels there). The
    time includes preprocessing and resizing the output back to the frame size,
    as in a real application.

    Returns ``ms_per_frame`` (mean over ``repeats`` runs), ``fps``,
    ``peak_mem_gb`` (peak memory allocated by PyTorch for this model and run;
    ``None`` on CPU) and ``n_frames``.
    """
    _sync(device)
    base = torch.cuda.memory_allocated() if device == "cuda" else 0
    model = make_model()
    infer(model, frames[:warmup_frames])
    _sync(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        infer(model, frames)
        _sync(device)
        times.append(time.perf_counter() - t0)
    peak = (torch.cuda.max_memory_allocated() - base) / 1024**3 if device == "cuda" else None
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    ms = 1000 * float(np.mean(times)) / len(frames)
    from .memory import _STATE

    # recorded so that timings made with different attention code are never mixed up
    attention = "sdpa" if _STATE["installed"] else "official"
    return {"ms_per_frame": ms, "fps": 1000 / ms, "peak_mem_gb": peak, "n_frames": len(frames),
            "encoder_attention": attention}
