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
