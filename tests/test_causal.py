"""The causal patch must match the official attention exactly where it should."""
import torch

from conftest import randomize_temporal


def _model(official, streaming=False):
    from vda_streaming.inference import load_model
    torch.manual_seed(0)
    return randomize_temporal(load_model("vits", None, "cpu", streaming=streaming))


@torch.no_grad()
def test_reimplementation_matches_official_without_mask(official):
    """Our attention code with the mask switched off == the official attention."""
    from vda_streaming import causal
    model = _model(official)
    x = torch.randn(1, 5, 3, 112, 112)
    ref = model(x)
    causal._STATE["mask"] = False
    try:
        with causal.causal_attention():
            ours = model(x)
    finally:
        causal._STATE["mask"] = True
    assert torch.allclose(ours, ref, atol=1e-5)


@torch.no_grad()
def test_first_frame_sees_only_itself(official):
    """With the mask, frame 0 of a clip == the official model on frame 0 alone."""
    from vda_streaming.causal import causal_attention
    model = _model(official)
    x = torch.randn(1, 6, 3, 112, 112)
    with causal_attention():
        y = model(x)
    assert torch.allclose(y[:, 0], model(x[:, :1])[:, 0], atol=1e-5)


@torch.no_grad()
def test_future_frames_do_not_leak(official):
    from vda_streaming.causal import causal_attention
    model = _model(official)
    x = torch.randn(1, 6, 3, 112, 112)
    x2 = x.clone()
    x2[:, 4:] = torch.randn_like(x2[:, 4:])
    with causal_attention():
        a, b = model(x), model(x2)
    assert torch.allclose(a[:, :4], b[:, :4], atol=1e-5)
    # the official, unmasked model does leak future frames into the past
    assert not torch.allclose(model(x)[:, :4], model(x2)[:, :4], atol=1e-5)


@torch.no_grad()
def test_context_manager_restores_state(official):
    from vda_streaming import causal
    with causal.causal_attention():
        assert causal._STATE["causal"]
    assert not causal._STATE["causal"]
