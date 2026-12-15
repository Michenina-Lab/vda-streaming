"""Fine-tune only the 4 temporal layers, with or without the causal mask.

The ViT encoder is frozen (as in the paper) and runs without gradients; the DPT
parts of the head are frozen too, so the only change is in the layers that mix
information across frames. The loss is the official ``VideoDepthLoss``
(scale-and-shift-invariant spatial loss + 10 x temporal gradient matching).
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .causal import set_causal


def freeze_except_temporal(model) -> int:
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.head.motion_modules.parameters():
        p.requires_grad_(True)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def forward_frozen_encoder(model, x: torch.Tensor) -> torch.Tensor:
    """Same as ``VideoDepthAnything.forward`` but the encoder runs under ``no_grad``."""
    B, T, C, H, W = x.shape
    with torch.no_grad():
        feats = model.pretrained.get_intermediate_layers(
            x.flatten(0, 1), model.intermediate_layer_idx[model.encoder], return_class_token=True)
    depth = model.head(feats, H // 14, W // 14, T)[0]
    depth = F.relu(F.interpolate(depth, size=(H, W), mode="bilinear", align_corners=True))
    return depth.squeeze(1).unflatten(0, (B, T))


def train_temporal_layers(model, dataset, causal: bool, steps: int = 2000, batch_size: int = 2,
                          lr: float = 1e-5, device: str = "cuda", log_every: int = 50,
                          num_workers: int = 2) -> list[dict]:
    """Returns the loss history. ``causal=False`` is the control run (same data, no mask)."""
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

    set_causal(causal)
    history, t0, it = [], time.time(), iter(loader)
    try:
        for step in range(1, steps + 1):
            imgs, disp, mask = (t.to(device) for t in next(it))
            with torch.autocast(device_type="cuda", enabled=use_amp):
                pred = forward_frozen_encoder(model, imgs)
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
