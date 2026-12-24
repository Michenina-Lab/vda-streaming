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


def test_index_pairing(tmp_path):
    from vda_streaming import data
    seq = _fake_bonn(tmp_path)
    # an extra depth map at the start shifts every index pair by one frame
    import shutil
    first = sorted((seq / "depth").glob("*.png"))[0]
    shutil.copy(first, seq / "depth" / f"{float(first.stem) - 0.033:.6f}.png")
    ts = data.associate(seq)
    idx = data.associate(seq, pairing="index")
    assert len(ts) == 12 and len(idx) == 12
    assert all(abs(float(r.stem) - float(d.stem)) < 0.02 for r, d in ts)
    off = data.pairing_offsets(seq)
    assert off["n_rgb"] == 12 and off["n_depth"] == 13 and off["gaps"].min() > 0.02
    s = data.load_sequence("fake", seq, max_frames=5, pairing="index")
    assert s.frames.shape == (5, 60, 80, 3)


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


def test_download_rejects_html_and_cleans_up(tmp_path, monkeypatch):
    """A server that answers with an HTML page must give a clear error, not BadZipFile."""
    import pytest
    from vda_streaming import data

    def fake_fetch(url, dest):
        dest.write_text("<html>blocked</html>")
    monkeypatch.setattr(data, "_fetch", fake_fetch)
    with pytest.raises(RuntimeError, match="did not return an archive"):
        data.download_bonn(["balloon2"], root=tmp_path)
    assert not list(tmp_path.glob("*.zip"))


def test_download_uses_valid_zip_and_replaces_broken_one(tmp_path, monkeypatch):
    import zipfile
    from vda_streaming import data

    src = _fake_bonn(tmp_path / "src", n=3)
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as zf:
        for p in src.rglob("*.png"):
            zf.write(p, f"rgbd_bonn_crowd2/{p.relative_to(src)}")
    root = tmp_path / "bonn"
    root.mkdir()
    (root / "rgbd_bonn_crowd2.zip").write_text("partial download")  # broken leftover
    monkeypatch.setattr(data, "_fetch", lambda url, dest: dest.write_bytes(good.read_bytes()))
    out = data.download_bonn(["crowd2"], root=root)
    assert (out["crowd2"] / "rgb").exists() and len(data.associate(out["crowd2"])) == 3


def test_tum_download_uses_mirror_and_extracts(tmp_path, monkeypatch):
    """First mirror fails, second returns a valid .tgz in TUM's layout."""
    import tarfile
    from vda_streaming import data

    src = _fake_bonn(tmp_path / "src", n=3)
    tgz = tmp_path / "good.tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(src, arcname="rgbd_dataset_freiburg1_desk")
    calls = []

    def fake_fetch(url, dest):
        calls.append(url)
        if "cvg.cit.tum.de" in url:
            raise OSError("mirror down")
        dest.write_bytes(tgz.read_bytes())
    monkeypatch.setattr(data, "_fetch", fake_fetch)
    out = data.download_tum(["fr1_desk"], root=tmp_path / "tum")
    assert len(calls) == 2 and "freiburg1/rgbd_dataset_freiburg1_desk.tgz" in calls[1]
    assert len(data.associate(out["fr1_desk"])) == 3


def test_lazy_sequences_load_on_demand(tmp_path):
    from vda_streaming.data import LazySequences
    a, b = _fake_bonn(tmp_path / "a", n=5), _fake_bonn(tmp_path / "b", n=7)
    seqs = LazySequences({"bonn/a": a, "tum/b": b}, max_frames=6)
    assert len(seqs) == 2 and list(seqs) == ["bonn/a", "tum/b"]
    assert seqs._cache is None
    lens = {n: len(s.frames) for n, s in seqs.items()}
    assert lens == {"bonn/a": 5, "tum/b": 6} and seqs._cache[0] == "tum/b"


def test_distillation_targets_the_teacher(tmp_path, official):
    """Without the mask, a student identical to its teacher has (almost) zero loss;
    with the mask it does not, and training never changes the teacher."""
    import copy
    from vda_streaming.data import BonnClipDataset
    from vda_streaming.inference import load_model
    from vda_streaming.train import train_temporal_layers
    torch.manual_seed(0)
    teacher = randomize_temporal(load_model("vits", None, "cpu"))
    teacher_before = copy.deepcopy(teacher.state_dict())
    ds = BonnClipDataset([_fake_bonn(tmp_path)], clip_len=4, size=56, length=4)
    kw = dict(steps=1, batch_size=1, lr=0.0, device="cpu", num_workers=0, teacher=teacher)
    same = train_temporal_layers(copy.deepcopy(teacher), ds, causal=False, **kw)
    masked = train_temporal_layers(copy.deepcopy(teacher), ds, causal=True, **kw)
    assert same[0]["total_loss"] < 1e-4 < masked[0]["total_loss"]
    student = copy.deepcopy(teacher)
    train_temporal_layers(student, ds, causal=True, **(kw | {"lr": 1e-3, "steps": 2}))
    assert all(torch.equal(teacher_before[k], v) for k, v in teacher.state_dict().items())
    t_mm, s_mm = teacher.head.motion_modules.state_dict(), student.head.motion_modules.state_dict()
    assert any(not torch.equal(t_mm[k], s_mm[k]) for k in t_mm)


def test_training_falls_back_to_a_smaller_batch(monkeypatch):
    from vda_streaming import train
    calls = []

    def fake_train(model, dataset, batch_size, **kw):
        calls.append(batch_size)
        if batch_size > 1:
            raise torch.cuda.OutOfMemoryError("fake")
        return [{"total_loss": 0.0}]

    monkeypatch.setattr(train, "train_temporal_layers", fake_train)
    models = []
    model, hist, bs = train.train_with_fallback(lambda: models.append(object()) or models[-1],
                                                lambda b: list(range(b)), batch_size=4, causal=True, steps=1)
    assert calls == [4, 2, 1] and bs == 1 and model is models[-1] and len(models) == 3
