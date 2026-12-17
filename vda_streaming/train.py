"""Fine-tune only the 4 temporal layers, with or without the causal mask.

The ViT encoder is frozen (as in the paper) and runs without gradients; the DPT
parts of the head are frozen too, so the only change is in the layers that mix
information across frames. The loss is the official ``VideoDepthLoss``
(scale-and-shift-invariant spatial loss + 10 x temporal gradient matching).

The target is either the ground-truth disparity of the clip, or, for
distillation, the output of a frozen *teacher*: the original offline model,
which sees the whole clip (past and future). Distillation needs no depth labels.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .causal import causal_attention, set_causal


def freeze_except_temporal(model) -> int:
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.head.motion_modules.parameters():
        p.requires_grad_(True)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def encode_frozen(model, x: torch.Tensor):
    """Frozen ViT encoder features of a (B, T, 3, H, W) clip, without gradients."""
    with torch.no_grad():
        return model.pretrained.get_intermediate_layers(
            x.flatten(0, 1), model.intermediate_layer_idx[model.encoder], return_class_token=True)


def decode(model, feats, shape) -> torch.Tensor:
    """The spatio-temporal head of ``model`` on encoder features: (B, T, H, W) disparity."""
    B, T, C, H, W = shape
    depth = model.head(feats, H // 14, W // 14, T)[0]
    depth = F.relu(F.interpolate(depth, size=(H, W), mode="bilinear", align_corners=True))
    return depth.squeeze(1).unflatten(0, (B, T))


def forward_frozen_encoder(model, x: torch.Tensor) -> torch.Tensor:
    """Same as ``VideoDepthAnything.forward`` but the encoder runs under ``no_grad``."""
    return decode(model, encode_frozen(model, x), x.shape)


def train_temporal_layers(model, dataset, causal: bool, steps: int = 2000, batch_size: int = 2,
                          lr: float = 1e-5, device: str = "cuda", log_every: int = 50,
                          num_workers: int = 2, teacher=None) -> list[dict]:
    """Returns the loss history. ``causal=False`` is the control run (same data, no mask).

    With ``teacher`` (a frozen copy of the original offline model), the target is
    the teacher's output on the same clip, computed without the causal mask, and
    the ground truth of the dataset is ignored (distillation). The teacher reuses
    the student's encoder features: both encoders are the same frozen weights.
    """
    from loss.loss import VideoDepthLoss  # official implementation

    n_trainable = freeze_except_temporal(model)
    print(f"Trainable parameters (temporal layers only): {n_trainable / 1e6:.2f}M")
    model.to(device).train()
    model.pretrained.eval()
    criterion = VideoDepthLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)

    if teacher is not None:
        teacher.to(device).eval().requires_grad_(False)
    set_causal(causal)
    history, t0, it = [], time.time(), iter(loader)
    try:
        for step in range(1, steps + 1):
            imgs, disp, mask = (t.to(device) for t in next(it))
            with torch.autocast(device_type="cuda", enabled=use_amp):
                feats = encode_frozen(model, imgs)
                if teacher is not None:
                    with torch.no_grad(), causal_attention(False):
                        disp = decode(teacher, feats, imgs.shape).float()
                    mask = torch.ones_like(disp, dtype=torch.bool)
                pred = decode(model, feats, imgs.shape)
            losses = criterion(pred.float(), disp, mask)
            opt.zero_grad(set_to_none=True)
            scaler.scale(losses["total_loss"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            rec = {k: float(v.detach()) for k, v in losses.items()} | {"step": step}
            history.append(rec)
            if step % log_every == 0 or step == 1:
                print(f"step {step:5d}  total {rec['total_loss']:.4f}  spatial {rec['spatial_loss']:.4f}  "
                      f"stable {rec['stable_loss']:.4f}  ({time.time() - t0:.0f}s)")
    finally:
        set_causal(False)
        model.eval()
    return history


def save_temporal_weights(model, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.head.motion_modules.state_dict(), path)


def train_with_fallback(make_model, make_dataset, batch_size: int, **kw):
    """``train_temporal_layers`` that halves the batch size if the GPU runs out of memory.

    ``make_model()`` returns a fresh model and ``make_dataset(batch_size)`` the
    training clips; both are rebuilt for every attempt, so a retry starts from
    the original weights. The number of steps stays the same. Returns
    ``(model, history, batch_size)``: keep the returned batch size for the next
    runs, so they do not hit the same error again.
    """
    import gc

    while True:
        model = make_model()
        try:
            history = train_temporal_layers(model, make_dataset(batch_size), batch_size=batch_size, **kw)
            return model, history, batch_size
        except torch.cuda.OutOfMemoryError:
            del model
            gc.collect()
            torch.cuda.empty_cache()
            if batch_size == 1:
                raise
            batch_size //= 2
            print(f"Out of GPU memory: retrying with batch size {batch_size}.")
