import numpy as np

from vda_streaming import metrics


def test_alignment_recovers_affine_prediction():
    rng = np.random.default_rng(0)
    gt = rng.uniform(0.5, 8.0, size=(10, 20, 30)).astype(np.float32)
    pred = (1.0 / gt - 0.05) / 3.0  # disparity with unknown scale 3 and shift 0.05
    res = metrics.evaluate(pred.astype(np.float32), gt)
    s, t = res["scale_shift"]
    assert abs(s - 3.0) < 1e-3 and abs(t - 0.05) < 1e-4
    assert res["mean"]["absrel"] < 1e-4 and res["mean"]["delta1"] == 1.0
    assert res["mean"]["tce"] < 1e-4


def test_per_frame_scale_jump_is_penalised():
    """One s,t per video: a frame whose scale jumps must show up as error."""
    rng = np.random.default_rng(0)
    gt = np.repeat(rng.uniform(1.0, 5.0, (1, 8, 8)), 4, axis=0).astype(np.float32)  # static scene
    pred = 1.0 / gt
    pred[2] *= 1.5
    res = metrics.evaluate(pred.astype(np.float32), gt)
    assert res["absrel"][2] > 0.1 and res["tce"][1] > 0.1


def test_invalid_pixels_ignored():
    gt = np.full((2, 4, 4), 3.0, dtype=np.float32)
    gt[:, 0, 0] = 0.0  # missing depth
    res = metrics.evaluate((1.0 / np.maximum(gt, 1e-3)).astype(np.float32), gt)
    assert res["mean"]["absrel"] < 1e-5


def test_bootstrap_interval_contains_mean_and_detects_shift():
    rng = np.random.default_rng(1)
    noise = [rng.normal(0, 1, 300) for _ in range(3)]
    m, lo, hi = metrics.block_bootstrap_mean(noise, n_boot=500)
    assert lo <= m <= hi and lo < 0 < hi + 0.5
    shifted = [x + 2.0 for x in noise]
    m2, lo2, hi2 = metrics.block_bootstrap_mean(shifted, n_boot=500)
    assert lo2 > 0


def test_paired_comparison_sign():
    a = {"v": {"absrel": np.full(100, 0.10)}}
    b = {"v": {"absrel": np.full(100, 0.12)}}
    m, lo, hi = metrics.paired_comparison(a, b, n_boot=200)
    assert abs(m - 0.02) < 1e-9 and lo > 0


def test_summary_and_paired_comparison_by_dataset():
    r = lambda v: {"absrel": np.full(50, v), "delta1": np.full(50, 1 - v), "tce": np.full(49, v / 10)}
    a = {"bonn/x": r(0.10), "tum/y": r(0.20)}
    b = {"bonn/x": r(0.12), "tum/y": r(0.15)}
    table = metrics.summary_table({"a": a, "b": b})
    assert "bonn absrel" in table.columns and "tum absrel" in table.columns
    assert abs(table.loc["a", "tum absrel"] - 0.20) < 1e-9
    m_bonn, *_ = metrics.paired_comparison(a, b, dataset="bonn", n_boot=100)
    m_tum, *_ = metrics.paired_comparison(a, b, dataset="tum", n_boot=100)
    assert abs(m_bonn - 0.02) < 1e-9 and abs(m_tum + 0.05) < 1e-9


def test_comparison_gif(tmp_path):
    from PIL import Image
    from vda_streaming.plots import save_comparison_gif
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, (4, 48, 64, 3), dtype=np.uint8)
    save_comparison_gif(frames, {"a": rng.random((4, 48, 64)), "b": rng.random((4, 48, 64))},
                        tmp_path / "x.gif", width=64)
    im = Image.open(tmp_path / "x.gif")
    assert im.n_frames == 4 and im.size == (3 * 64, 48 + 22)


def test_video_average_and_paper_comparison():
    import numpy as np
    from vda_streaming.experiments import paper_comparison
    from vda_streaming.metrics import video_average

    per_video = {"bonn/a": {"mean": {"absrel": 0.1, "delta1": 0.9}, "absrel": np.full(10, 0.1)},
                 "bonn/b": {"mean": {"absrel": 0.2, "delta1": 0.8}, "absrel": np.full(30, 0.2)},
                 "tum/c": {"mean": {"absrel": 0.5, "delta1": 0.5}, "absrel": np.full(5, 0.5)}}
    assert abs(video_average(per_video, "absrel", dataset="bonn") - 0.15) < 1e-12
    table = paper_comparison(per_video, "vits")
    assert abs(table.loc["difference", "absrel"] - (0.15 - 0.083)) < 1e-4
