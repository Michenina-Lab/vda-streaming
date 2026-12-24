"""Memory-efficient attention for the DINOv2 encoder.

Without xFormers (the default on Colab and Kaggle), the official DINOv2
attention builds the full (tokens x tokens) attention matrix for every frame
and head at once. For ViT-L on a 32-frame window at 518 px that is
32 x 16 x 1814^2 floats, about 6.3 GB, which does not fit on a 16 GB T4 next
to the rest of the model. ``install()`` replaces it with PyTorch's
``scaled_dot_product_attention``: the same formula, softmax(q k^T / sqrt(d)) v,
computed in blocks so the matrix is never stored whole.

It also runs the encoder on at most ``ENCODER_CHUNK`` frames at a time. The
encoder treats every frame independently, so this changes nothing in the
output; it only caps the memory of the encoder's activations.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

ENCODER_CHUNK = 8
_STATE = {"installed": False, "orig": None, "orig_layers": None}


def _forward(self, x):
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    # the default scale of scaled_dot_product_attention is 1/sqrt(head_dim) = self.scale
    x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)
    x = x.transpose(1, 2).reshape(B, N, C)
    return self.proj_drop(self.proj(x))


def _get_intermediate_layers(self, x, *args, **kwargs):
    orig = _STATE["orig_layers"]
    if x.shape[0] <= ENCODER_CHUNK:
        return orig(self, x, *args, **kwargs)
    parts = [orig(self, c, *args, **kwargs) for c in x.split(ENCODER_CHUNK)]

    def cat(items):
        if isinstance(items[0], torch.Tensor):
            return torch.cat(items, dim=0)
        return tuple(cat(list(group)) for group in zip(*items))

    return cat(parts)


def install() -> None:
    """Patch the encoder attention once (needs the official repo on ``sys.path``)."""
    if _STATE["installed"]:
        return
    from video_depth_anything.dinov2 import DinoVisionTransformer
    from video_depth_anything.dinov2_layers.attention import Attention

    _STATE["orig"] = Attention.forward
    _STATE["orig_layers"] = DinoVisionTransformer.get_intermediate_layers
    Attention.forward = _forward
    DinoVisionTransformer.get_intermediate_layers = _get_intermediate_layers
    _STATE["installed"] = True


def uninstall() -> None:
    """Restore the official attention (used by the tests)."""
    if _STATE["installed"]:
        from video_depth_anything.dinov2 import DinoVisionTransformer
        from video_depth_anything.dinov2_layers.attention import Attention

        Attention.forward = _STATE["orig"]
        DinoVisionTransformer.get_intermediate_layers = _STATE["orig_layers"]
        _STATE["installed"] = False
