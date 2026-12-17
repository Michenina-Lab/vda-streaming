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
  data.py               Bonn and TUM RGB-D download, RGB/depth association, lazy loading, training clips
  inference.py          offline, official streaming, streaming with a chosen cache, single frame
  causal.py             causal mask for the temporal attention layers (context manager)
  metrics.py            per-video scale/shift alignment, AbsRel, δ1, flicker proxy, paired block bootstrap
  train.py              fine-tunes only the 4 temporal layers (official VideoDepthLoss), on ground truth or by distillation from the offline model
  experiments.py        runs a method over several videos, drift slope, save/load results
  benchmark.py          time per frame and peak GPU memory of each inference method, GPU name
  hub.py                loads the results and weights of a finished run (Hugging Face or a local folder)
  plots.py              figures used in the notebook
notebooks/
  streaming_vda.ipynb   the project notebook (Colab / Kaggle), in the style of the course TPs
tests/                  CPU tests with random weights (pytest)
```

The official model code is **not** copied: `setup_official_repo()` clones
[DepthAnything/Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything)
at commit `4f5ae23` into `third_party/` and puts it on `sys.path`.

## Running

Open `notebooks/streaming_vda.ipynb` in Colab or Kaggle with a GPU (on Kaggle,
turn Internet on) and choose `MODE` in the configuration cell.

**`MODE = "load"`** reuses our finished runs: the per-frame results and the
fine-tuned temporal layers (causal, control and distillation, every seed) are
downloaded from the Hugging Face repository in `LOAD_FROM`, nothing is trained,
and only the example figures are recomputed (about 15 to 20 minutes on a T4,
mostly the dataset download). `LOAD_FROM` can also be a folder, e.g.
`/kaggle/input/` with finished Kaggle runs attached as inputs. The run size is
set automatically to the one of the finished run (`overnight` for ViT-S,
`large` for ViT-L).

Files in the Hugging Face repository, one folder per encoder:

```
vits/results.pkl  vits/single.pkl  vits/speed_vits.csv  vits/temporal_{causal,control,distill}_vits_s{0,1,2}.pth
vitl/results.pkl  vitl/single.pkl  vitl/speed_vitl.csv  vitl/temporal_{causal,control,distill}_vitl_s0.pth
```

The ViT-L files derive from Video-Depth-Anything-Large, which is licensed
CC-BY-NC-4.0 (non-commercial); ViT-S derives from the Apache-2.0 Small model.

**`MODE = "train"`** computes everything; pick `RUN_SIZE`:

| `RUN_SIZE` | Eval videos | Frames/video | Fine-tuning | Time on a T4 (estimate) |
| --- | --- | --- | --- | --- |
| `quick` | 2 Bonn + 1 TUM | 100 | 1 seed, 100 steps | minutes |
| `standard` | 5 Bonn + 3 TUM | 300 | 1 seed, 1500 steps, 4 train videos | 2–3 h |
| `overnight` | 5 Bonn + 6 TUM | 500 | 3 seeds, 1500 steps, 6 train videos | 7–9 h |
| `large` (ViT-L) | 5 Bonn + 6 TUM | 500 | 1 seed, 1500 steps, 6 train videos, 3 cache settings | 7–9 h |

For `overnight`, use Kaggle's *Save Version > Save & Run All* so it runs in the
background. Part 5 checks the elapsed time and skips seeds that would not fit
in `TIME_BUDGET_H` (11 h, below Kaggle's 12 h limit). Trained weights and results
are saved in `outputs/` as they are produced.

Locally:

```bash
pip install -e ".[test]" torch torchvision
python -c "from vda_streaming.setup import setup_official_repo; setup_official_repo()"
pytest -q            # 26 tests, CPU, about 1 min
```

## Experiments in the notebook

1. Offline vs official streaming on Bonn and TUM (paired, with block-bootstrap CIs, per dataset).
2. Offline with a causal mask: does removing the future alone reproduce the drop?
3. Drift: per-frame error against frame index.
4. Streaming cache length: 1 to 31 past frames.
5. Fine-tune the temporal layers on other Bonn videos, **causal vs control (no mask)**, over 1–3 seeds,
   evaluated in streaming on Bonn and on TUM (never seen in training).
6. Single-image sanity check after fine-tuning.

## Caveats

- Training uses Bonn sequences, so fine-tuned results on Bonn are not zero-shot.
  TUM RGB-D is the cross-dataset check, and the control run separates the effect
  of the mask from in-domain adaptation. Both datasets are indoor Kinect data.
- `tce` is a simple flicker proxy, not the paper's TAE (which needs camera poses).
- Defaults use ViT-S and 300 frames per video to fit a free GPU; the paper's
  headline numbers use ViT-L and up to 500 frames.
