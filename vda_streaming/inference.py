"""Offline, streaming and single-frame inference with the official model.

All functions return *relative disparity* (the raw model output, defined up to an
unknown scale and shift), at the original frame resolution, as float32 numpy.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .setup import MODEL_CONFIGS


def load_model(encoder: str = "vits", ckpt: str | Path | None = None, device: str = "cuda",
               streaming: bool = False, temporal_weights: str | Path | None = None):
    """Build the offline or the streaming model and load its weights.

    ``temporal_weights`` optionally overrides the 4 temporal layers with a file
    saved by ``train.save_temporal_weights`` (our fine-tuned layers).
    """
    from .memory import install as memory_efficient_attention
    memory_efficient_attention()   # same output, much less GPU memory (needed for ViT-L)
    if streaming:
        from video_depth_anything.video_depth_stream import VideoDepthAnything
    else:
        from video_depth_anything.video_depth import VideoDepthAnything
    model = VideoDepthAnything(**MODEL_CONFIGS[encoder])
    if ckpt is not None:
        model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    if temporal_weights is not None:
        model.head.motion_modules.load_state_dict(torch.load(temporal_weights, map_location="cpu"))
    return model.to(device).eval()


def make_transform(input_size: int = 518):
    """The official preprocessing (resize short side, ImageNet normalisation)."""
    from torchvision.transforms import Compose
    from video_depth_anything.util.transform import NormalizeImage, PrepareForNet, Resize

    return Compose([
        Resize(width=input_size, height=input_size, resize_target=False, keep_aspect_ratio=True,
               ensure_multiple_of=14, resize_method="lower_bound",
               image_interpolation_method=cv2.INTER_CUBIC),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ])


def _amp(device: str, fp32: bool):
    return torch.autocast(device_type="cuda", enabled=(device == "cuda" and not fp32))


def offline_infer(model, frames: np.ndarray, device: str = "cuda", input_size: int = 518,
                  fp32: bool = False) -> np.ndarray:
    """The paper's method: 32-frame windows, overlap, key frames and stitching."""
    if device == "cpu":
        fp32 = True
    depth, _ = model.infer_video_depth(frames, target_fps=-1, input_size=input_size,
                                       device=device, fp32=fp32)
    return depth.astype(np.float32)


def reset_stream(model) -> None:
    """Clear the streaming model's internal cache before a new video."""
    model.transform = None
    model.frame_id_list = []
    model.frame_cache_list = []
    model.id = -1


def stream_infer(model_stream, frames: np.ndarray, device: str = "cuda", input_size: int = 518,
                 fp32: bool = False) -> np.ndarray:
    """The authors' training-free streaming mode, one frame at a time."""
    if device == "cpu":
        fp32 = True
    reset_stream(model_stream)
    out = [model_stream.infer_video_depth_one(f, input_size=input_size, device=device, fp32=fp32)
           for f in frames]
    return np.stack(out).astype(np.float32)


@torch.no_grad()
def stream_infer_cache(model_stream, frames: np.ndarray, cache_len: int = 31, n_anchor: int = 2,
                       device: str = "cuda", input_size: int = 518, fp32: bool = False) -> np.ndarray:
    """Streaming with a configurable memory, for the cache-length experiment.

    Each new frame attends to ``cache_len`` cached frames: the first ``n_anchor``
    frames of the video (anchors that fix the scale, like the paper's key frames)
    plus the ``cache_len - n_anchor`` most recent frames. ``cache_len`` must be
    <= 31 because the temporal positional encoding covers 32 positions.
    Note: this is our own cache policy. The official ``infer_video_depth_one``
    attends to frame 0, frame t-41 and the 29 most recent frames (it mimics the
    offline key frames); with ``cache_len=31, n_anchor=2`` we use two copies of
    frame 0 instead of frame 0 and frame t-41, and otherwise the same frames.
    """
    assert 1 <= cache_len <= 31 and 0 <= n_anchor <= cache_len
    if device == "cpu":
        fp32 = True
    transform = make_transform(input_size)
    h0, w0 = frames.shape[1:3]
    n_recent = cache_len - n_anchor
    anchors, recent, out = [], [], []
    for i, frame in enumerate(frames):
        x = torch.from_numpy(transform({"image": frame.astype(np.float32) / 255.0})["image"])
        x = x[None, None].to(device)
        with _amp(device, fp32):
            feats = model_stream.forward_features(x)
            if i == 0:
                # like the official code, the cache starts filled with copies of frame 0
                depth, cache = model_stream.forward_depth(feats, x.shape)
                anchors, recent = [cache] * n_anchor, [cache] * n_recent
            else:
                ctx = anchors + recent
                stacked = [torch.cat([c[j] for c in ctx], dim=1) for j in range(len(ctx[0]))]
                depth, cache = model_stream.forward_depth(feats, x.shape, cached_hidden_state_list=stacked)
                recent.append(cache)
                if len(recent) > n_recent:
                    recent.pop(0)
        depth = F.interpolate(depth.float().flatten(0, 1).unsqueeze(1), size=(h0, w0),
                              mode="bilinear", align_corners=True)
        out.append(depth[-1, 0].cpu().numpy())
    return np.stack(out).astype(np.float32)


@torch.no_grad()
def single_frame_infer(model, frames: np.ndarray, device: str = "cuda", input_size: int = 518,
                       fp32: bool = False) -> np.ndarray:
    """Each frame alone (a clip of length 1): the 'image model' setting of Table 2."""
    if device == "cpu":
        fp32 = True
    transform = make_transform(input_size)
    h0, w0 = frames.shape[1:3]
    out = []
    for frame in frames:
        x = torch.from_numpy(transform({"image": frame.astype(np.float32) / 255.0})["image"])
        with _amp(device, fp32):
            d = model.forward(x[None, None].to(device))
        d = F.interpolate(d.float(), size=(h0, w0), mode="bilinear", align_corners=True)
        out.append(d[0, 0].cpu().numpy())
    return np.stack(out).astype(np.float32)
