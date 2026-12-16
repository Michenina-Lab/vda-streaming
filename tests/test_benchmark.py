import numpy as np
import torch


def test_benchmark_on_cpu(official):
    from vda_streaming import inference as inf
    from vda_streaming.benchmark import benchmark, hardware_info
    torch.manual_seed(0)
    frames = np.random.default_rng(0).integers(0, 255, size=(4, 64, 80, 3), dtype=np.uint8)
    r = benchmark(lambda: inf.load_model("vits", None, "cpu", streaming=True),
                  lambda m, f: inf.stream_infer(m, f, "cpu", input_size=56), frames, "cpu", warmup_frames=2)
    assert r["n_frames"] == 4 and r["ms_per_frame"] > 0
    assert np.isclose(r["fps"], 1000 / r["ms_per_frame"]) and r["peak_mem_gb"] is None
    info = hardware_info("cpu")
    assert info["device"] == "cpu" and "torch" in info
