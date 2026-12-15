# Streaming Video Depth Anything

Course project (M2 Deep Learning for Computer Vision, Télécom Paris) on
[Video Depth Anything](https://arxiv.org/abs/2501.12375) (Chen et al., CVPR 2025).

**Question.** The official training-free streaming mode loses accuracy compared with
offline inference (the authors report δ1 0.926 → 0.836 on ScanNet). Is this caused by
causality (the temporal attention was trained to see future frames) or by drift over
time, and does a small causal fine-tune of the temporal layers recover it?

## Layout

```
vda_streaming/          helper package, imported by the notebook
  setup.py              clones the official repo at a pinned commit, downloads weights
  data.py               Bonn RGB-D download, RGB/depth association, training clips
  inference.py          offline, official streaming, streaming with a chosen cache, single frame
  causal.py             causal mask for the temporal attention layers (context manager)
  metrics.py            per-video scale/shift alignment, AbsRel, δ1, flicker proxy, paired block bootstrap
  train.py              fine-tunes only the 4 temporal layers with the official VideoDepthLoss
  experiments.py        runs a method over several videos, drift slope, save/load results
  plots.py              figures used in the notebook
notebooks/
  streaming_vda.ipynb   the project notebook (Colab / Kaggle), in the style of the course TPs
tests/                  CPU tests with random weights (pytest)
```

The official model code is **not** copied: `setup_official_repo()` clones
[DepthAnything/Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything)
at commit `4f5ae23` into `third_party/` and puts it on `sys.path`.

## Running

Open `notebooks/streaming_vda.ipynb` in Colab or Kaggle with a GPU. Because the
repository is private, add a GitHub token with read access as a secret named
`GITHUB_TOKEN` (or make the repository public). Set `QUICK = True` in the
configuration cell for a dry run of every part in a few minutes.

Locally:

```bash
pip install -e ".[test]" torch torchvision
python -c "from vda_streaming.setup import setup_official_repo; setup_official_repo()"
pytest -q            # 15 tests, CPU, about 15 s
```

## Experiments in the notebook

1. Offline vs official streaming on the 5 Bonn evaluation videos (paired, with block-bootstrap CIs).
2. Offline with a causal mask: does removing the future alone reproduce the drop?
3. Drift: per-frame error against frame index.
4. Streaming cache length: 1 to 31 past frames.
5. Fine-tune the temporal layers on other Bonn videos, **causal vs control (no mask)**, evaluated in streaming.
6. Single-image sanity check after fine-tuning.

## Caveats

- Training and evaluation both use Bonn (different sequences), so the fine-tuned
  results are not zero-shot. The control run is there to separate the effect of
  the mask from in-domain adaptation.
- `tce` is a simple flicker proxy, not the paper's TAE (which needs camera poses).
- Defaults use ViT-S and 300 frames per video to fit a free GPU; the paper's
  headline numbers use ViT-L and up to 500 frames.
