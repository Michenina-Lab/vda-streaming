import torch


def test_memory_efficient_attention_matches_official(official):
    from video_depth_anything.dinov2_layers.attention import Attention, MemEffAttention
    from vda_streaming import memory

    torch.manual_seed(0)
    for cls in (Attention, MemEffAttention):
        layer = cls(dim=64, num_heads=4, qkv_bias=True).eval()
        x = torch.randn(3, 50, 64)
        memory.uninstall()
        with torch.no_grad():
            ref = layer(x)
        memory.install()
        with torch.no_grad():
            out = layer(x)
        memory.uninstall()
        assert torch.allclose(out, ref, atol=1e-5), (out - ref).abs().max()


def test_full_model_unchanged(official):
    from vda_streaming import memory
    from vda_streaming.inference import load_model
    from conftest import randomize_temporal

    torch.manual_seed(0)
    model = randomize_temporal(load_model("vits", None, "cpu"))  # load_model installs the patch
    from vda_streaming import memory as mem
    mem.ENCODER_CHUNK = 3          # 10 frames in chunks of 3, 3, 3, 1
    x = torch.randn(1, 10, 3, 70, 98)
    with torch.no_grad():
        patched = model(x)
        memory.uninstall()
        ref = model(x)
    mem.ENCODER_CHUNK = 8
    assert torch.allclose(patched, ref, rtol=1e-4, atol=1e-4), (patched - ref).abs().max()
