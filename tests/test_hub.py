import pickle

import pytest


def test_restore_from_local_folders(tmp_path):
    from vda_streaming.hub import restore_outputs
    for run, keys in [("run_a", ["offline"]), ("run_b", ["offline", "streaming_distill_s0"])]:
        out = tmp_path / "input" / run / "vda-streaming" / "outputs"
        out.mkdir(parents=True)
        with open(out / "results.pkl", "wb") as f:
            pickle.dump({k: {} for k in keys}, f)
        (out / f"temporal_causal_vits_s0.pth").write_bytes(b"x")
        (out / f"temporal_{'distill' if run == 'run_b' else 'control'}_vits_s0.pth").write_bytes(b"x")
        (out / "temporal_causal_vitl_s0.pth").write_bytes(b"x")   # other encoder: ignored
    names = restore_outputs(str(tmp_path / "input"), "vits", tmp_path / "outputs")
    assert names == ["results.pkl", "temporal_causal_vits_s0.pth", "temporal_control_vits_s0.pth",
                     "temporal_distill_vits_s0.pth"]
    with open(tmp_path / "outputs" / "results.pkl", "rb") as f:
        assert "streaming_distill_s0" in pickle.load(f)   # the most complete results.pkl wins


def test_restore_raises_when_nothing_found(tmp_path):
    from vda_streaming.hub import restore_outputs
    with pytest.raises(FileNotFoundError):
        restore_outputs(str(tmp_path), "vits", tmp_path / "outputs")


def test_cached_run_skips_loaded_results():
    import numpy as np
    from types import SimpleNamespace
    from vda_streaming.experiments import cached_run
    calls = []
    infer = lambda f: calls.append(len(f)) or np.zeros(f.shape[:3])
    seqs = {"a": SimpleNamespace(frames=np.zeros((3, 4, 5, 3))), "b": SimpleNamespace(frames=np.zeros((2, 4, 5, 3)))}
    res, kept = cached_run({"m": {"a": 1, "b": 2}}, "m", infer, seqs, keep="b")
    assert res == {"a": 1, "b": 2} and kept.shape == (2, 4, 5) and calls == [2]
    res, kept = cached_run({"m": {}}, "m", infer, seqs)
    assert kept is None and calls == [2]
