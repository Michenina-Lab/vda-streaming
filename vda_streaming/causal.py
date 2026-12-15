"""A causal mask for the temporal attention layers of Video Depth Anything.

In the official model, the temporal attention over the N frames of a clip has no
mask: every frame attends to past and future frames. Streaming can only use the
past. ``causal_attention()`` switches every temporal attention layer to a causal
mask (frame t attends to frames <= t), for inference and for training.

Implementation: we replace ``TemporalAttention.forward`` with a version that is
identical to the official one except for the attention call, which goes through
``torch.nn.functional.scaled_dot_product_attention(..., is_causal=...)``. The
streaming path (``cached_hidden_states`` given) is left untouched, because it is
already causal by construction.
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F
from einops import rearrange

# "mask" is only switched off by the tests, to check our re-implementation
# against the official attention.
_STATE = {"installed": False, "causal": False, "orig": None, "mask": True}


def _forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None,
             video_length=None, cached_hidden_states=None):
    if cached_hidden_states is not None or not _STATE["causal"]:
        return _STATE["orig"](self, hidden_states, encoder_hidden_states, attention_mask,
                              video_length, cached_hidden_states)
    assert encoder_hidden_states is None and attention_mask is None
    from video_depth_anything.motion_module.attention import apply_rotary_emb

    d = hidden_states.shape[1]  # number of spatial positions
    hidden_states = rearrange(hidden_states, "(b f) d c -> (b d) f c", f=video_length)
    input_hidden_states = hidden_states
    if self.pos_encoder is not None:
        hidden_states = self.pos_encoder(hidden_states)
    if self.group_norm is not None:
        hidden_states = self.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

    q, k, v = self.to_q(hidden_states), self.to_k(hidden_states), self.to_v(hidden_states)
    if self.freqs_cis is not None:
        q, k = apply_rotary_emb(q, k, self.freqs_cis[: q.shape[1]].to(q.device))

    def heads(x):  # (B, F, C) -> (B, heads, F, C/heads)
        return x.reshape(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)

    out = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), is_causal=_STATE["mask"])
    out = out.transpose(1, 2).reshape(out.shape[0], out.shape[2], -1)
    out = self.to_out[1](self.to_out[0](out))
    out = rearrange(out, "(b d) f c -> (b f) d c", d=d)
    return out, input_hidden_states


def install() -> None:
    """Patch ``TemporalAttention`` once (needs the official repo on ``sys.path``)."""
    if _STATE["installed"]:
        return
    from video_depth_anything.motion_module.motion_module import TemporalAttention

    _STATE["orig"] = TemporalAttention.forward
    TemporalAttention.forward = _forward
    _STATE["installed"] = True


@contextlib.contextmanager
def causal_attention(enabled: bool = True):
    """``with causal_attention(): ...`` runs the temporal layers with a causal mask."""
    install()
    previous = _STATE["causal"]
    _STATE["causal"] = enabled
    try:
        yield
    finally:
        _STATE["causal"] = previous


def set_causal(enabled: bool) -> None:
    """Non-context version, convenient for training loops."""
    install()
    _STATE["causal"] = enabled
