import numpy as np
import torch

from conftest import randomize_temporal


def _frames(n=5, h=96, w=128):
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(n, h, w, 3), dtype=np.uint8)


@torch.no_grad()
def test_all_inference_modes_run(official):
    from vda_streaming import inference as inf
    torch.manual_seed(0)
    off = randomize_temporal(inf.load_model("vits", None, "cpu"))
    st = randomize_temporal(inf.load_model("vits", None, "cpu", streaming=True))
    st.load_state_dict(off.state_dict())
    f = _frames()
    for out in [inf.offline_infer(off, f, "cpu", input_size=112),
                inf.stream_infer(st, f, "cpu", input_size=112),
                inf.stream_infer_cache(st, f, cache_len=8, n_anchor=2, device="cpu", input_size=112),
                inf.stream_infer_cache(st, f, cache_len=1, n_anchor=0, device="cpu", input_size=112),
                inf.single_frame_infer(off, f, "cpu", input_size=112)]:
        assert out.shape == (5, 96, 128) and np.isfinite(out).all()


@torch.no_grad()
def test_first_streamed_frame_equals_single_frame(official):
    """With nothing in the past yet, streaming frame 0 is just the image model."""
    from vda_streaming import inference as inf
    torch.manual_seed(0)
    off = randomize_temporal(inf.load_model("vits", None, "cpu"))
    st = inf.load_model("vits", None, "cpu", streaming=True)
    st.load_state_dict(off.state_dict())
    f = _frames(2)
    a = inf.stream_infer(st, f, "cpu", input_size=112)[0]
    b = inf.single_frame_infer(off, f, "cpu", input_size=112)[0]
    assert np.allclose(a, b, atol=1e-4)


@torch.no_grad()
def test_reset_between_videos(official):
    from vda_streaming import inference as inf
    torch.manual_seed(0)
    st = randomize_temporal(inf.load_model("vits", None, "cpu", streaming=True))
    f = _frames(4)
    a = inf.stream_infer(st, f, "cpu", input_size=112)
    b = inf.stream_infer(st, f, "cpu", input_size=112)
    assert np.allclose(a, b)
