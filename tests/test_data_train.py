import cv2
import numpy as np
import torch

from conftest import randomize_temporal


def _fake_bonn(tmp_path, n=12, h=60, w=80):
    seq = tmp_path / "rgbd_bonn_fake"
    (seq / "rgb").mkdir(parents=True)
    (seq / "depth").mkdir()
    rng = np.random.default_rng(0)
    for i in range(n):
        t = 1548266469.0 + i / 30
        cv2.imwrite(str(seq / "rgb" / f"{t:.6f}.png"), rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
        depth = (rng.uniform(0.5, 5.0, (h, w)) * 5000).astype(np.uint16)
        depth[0, :5] = 0
        cv2.imwrite(str(seq / "depth" / f"{t + 0.004:.6f}.png"), depth)
    return seq


def test_association_and_loading(tmp_path):
    from vda_streaming import data
    seq = _fake_bonn(tmp_path)
    pairs = data.associate(seq)
    assert len(pairs) == 12
    s = data.load_sequence("fake", seq, max_frames=5)
    assert s.frames.shape == (5, 60, 80, 3) and s.depths.shape == (5, 60, 80)
    assert s.depths.max() < 5.01 and (s.depths == 0).any()


def test_clip_dataset(tmp_path):
    from vda_streaming.data import BonnClipDataset
    ds = BonnClipDataset([_fake_bonn(tmp_path)], clip_len=4, size=56)
    img, disp, mask = ds[0]
    assert img.shape == (4, 3, 56, 56) and disp.shape == (4, 56, 56) and mask.dtype == torch.bool


def test_two_training_steps_change_only_temporal_layers(tmp_path, official):
    from vda_streaming.data import BonnClipDataset
    from vda_streaming.inference import load_model
    from vda_streaming.train import save_temporal_weights, train_temporal_layers
    torch.manual_seed(0)
    model = randomize_temporal(load_model("vits", None, "cpu"))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    ds = BonnClipDataset([_fake_bonn(tmp_path)], clip_len=4, size=56, length=4)
    hist = train_temporal_layers(model, ds, causal=True, steps=2, batch_size=1, lr=1e-3,
                                 device="cpu", num_workers=0)
    assert len(hist) == 2 and np.isfinite(hist[-1]["total_loss"])
    after = model.state_dict()
    changed = [k for k in before if not torch.equal(before[k], after[k])]
    assert changed and all(k.startswith("head.motion_modules") for k in changed)
    save_temporal_weights(model, tmp_path / "t.pth")
    m2 = load_model("vits", None, "cpu", temporal_weights=tmp_path / "t.pth")
    assert all(torch.equal(m2.head.motion_modules.state_dict()[k], v)
               for k, v in model.head.motion_modules.state_dict().items())
