# vda-streaming

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/arXiv-2501.12375-b31b1b)](https://arxiv.org/abs/2501.12375)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-results%20%26%20weights-yellow)](https://huggingface.co/Pascaline1/vda-streaming-results)

**vda-streaming** studies [Video Depth Anything](https://arxiv.org/abs/2501.12375) (VDA, Chen et al., CVPR 2025)
when it runs on a live stream, one frame at a time, instead of on a whole video.
VDA's temporal attention is trained to see past *and* future frames. The authors' training-free streaming
mode can only see the past, and it loses accuracy (δ1 0.926 → 0.836 on ScanNet, reported in their README).
We test why, and we try two ways to recover the loss without retraining the whole model:
causal fine-tuning of the temporal layers, and distillation from the offline model.
All results below use the small ViT-S backbone.
*[Once the ViT-L run is done: "All results use ViT-S, and we check the main findings with ViT-L, the paper's main model."]*

The project was carried out for the course *Deep Learning for Computer Vision* at Télécom Paris (IP Paris).

<p align="center">
  <img src="assets/rollercoaster.gif" alt="Input video, offline depth, streaming depth" width="100%">
  <br><em>Input, offline VDA (sees the whole clip) and streaming VDA (sees only past frames), ViT-S.
  Video from the official repository (DAVIS).</em>
</p>

## Installation

### Dependencies

vda-streaming requires:

- Python (>= 3.9)
- PyTorch (>= 2.0) and torchvision
- NumPy, OpenCV, Matplotlib, pandas
- einops, easydict, huggingface_hub

The model code is the official one, cloned at a pinned commit on first use. A GPU is recommended;
everything also runs on CPU, slowly.

### User installation

```bash
git clone https://github.com/Michenina-Lab/vda-streaming.git
cd vda-streaming
pip install -e .
```

On Colab or Kaggle, the first cell of the notebook does this for you (on Kaggle, turn Internet on).
Datasets are downloaded to `data/`, results and trained weights are saved to `outputs/`.

## Usage

Everything runs from one notebook, `notebooks/streaming_vda.ipynb`, written in the style of the course's
exercise sheets: each part ends with questions to answer.

| `MODE` | What it does | Run time (T4) |
| --- | --- | --- |
| `"load"` | Downloads our results and fine-tuned weights from [Hugging Face](https://huggingface.co/Pascaline1/vda-streaming-results), trains nothing, recomputes only the figures | about 15–20 min |
| `"train"` | Computes everything from scratch, at the size chosen by `RUN_SIZE` | see below |

| `RUN_SIZE` | Evaluation videos | Frames per video | Fine-tuning | Run time (T4) |
| --- | --- | --- | --- | --- |
| `quick` | 2 Bonn + 1 TUM | 100 | 1 seed, 100 steps | about 15 min |
| `standard` | 5 Bonn + 3 TUM | 300 | 1 seed, 1500 steps | about 2 h |
| `overnight` (ViT-S) | 5 Bonn + 6 TUM | 500 | 3 seeds, 1500 steps | about 5 h |
| `large` (ViT-L) | 5 Bonn + 6 TUM | 500 | 1 seed, 1500 steps | about 7–9 h *[replace with the measured time]* |

- Choose the model with `ENCODER = "vits"` (28M parameters) or `"vitl"` (382M, the paper's main model).
- For long runs on Kaggle, use *Save Version > Save & Run All*. `TIME_BUDGET_H` (11 h) skips seeds that would not fit in Kaggle's 12 h limit.
- `LOAD_FROM` can also be a folder, e.g. `"/kaggle/input/"` with finished Kaggle runs attached, to resume a run.
- If the GPU runs out of memory during training, the batch size is halved automatically.
- `python scripts/make_samples.py --video <file.mp4> --out <file.gif>` makes animations like the one above.

The helper code lives in the `vda_streaming` package:

| Module | Content |
| --- | --- |
| `setup.py` | clones the official repository at a pinned commit, downloads the weights |
| `data.py` | Bonn RGB-D Dynamic and TUM RGB-D download, RGB/depth association, training clips |
| `inference.py` | offline, official streaming, streaming with a chosen cache, single frame |
| `causal.py` | causal mask for the temporal attention layers |
| `train.py` | fine-tunes only the 4 temporal layers, on ground truth or by distillation |
| `metrics.py` | per-video scale and shift alignment, AbsRel, δ1, flicker, paired block bootstrap |
| `benchmark.py` | time per frame and peak GPU memory |
| `hub.py` | loads a finished run from Hugging Face or a local folder |
| `experiments.py`, `plots.py` | running methods over videos, figures and animations |

`pytest -q` runs 27 tests on CPU with random weights (about 1 min).

## Method

**Question.** Why does streaming lose accuracy? Two explanations predict different things:

- **Causality:** the temporal attention was trained to see future frames and now cannot. Then removing the
  future from the *offline* model should reproduce the drop, with no cache involved.
- **Drift:** errors pile up over time in the cache. Then the streaming error should grow with the frame index.

**Methods compared**, all with the same pretrained weights unless trained:

| Method | Sees future frames at test time | Trained | Training target |
| --- | --- | --- | --- |
| Offline (reference) | yes (32-frame windows) | no | – |
| Offline with causal mask | no | no | – |
| Streaming, zero-shot (official) | no | no | – |
| Streaming, cache of 1 to 31 frames | no | no | – |
| Streaming, fine-tuned causal | no | temporal layers | Bonn sensor depth, causal mask |
| Streaming, fine-tuned control | no | temporal layers | Bonn sensor depth, no mask |
| Streaming, distilled | no | temporal layers | output of the offline model (no labels) |

- Only the 4 temporal layers train (4.25M parameters for ViT-S); the encoder and the DPT layers stay frozen.
  Loss: the official `VideoDepthLoss` (scale-and-shift-invariant loss + 10 × temporal gradient matching).
- The **control** run uses the same data, seed and steps as the causal run, without the mask. It separates the
  effect of the mask from the effect of training on Bonn.
- **Distillation**: the frozen offline model (the teacher) sees each training clip whole; the causal student
  learns to reproduce its output. It needs no depth labels.
- **Data:** training on 6 Bonn RGB-D Dynamic sequences; evaluation on 5 other Bonn sequences and on 6 TUM RGB-D
  sequences, never used in training.
- **Metrics:** AbsRel and δ1 after one least-squares scale and shift per video (in disparity), as in the paper's
  benchmark; `tce`, a simple flicker measure. Differences are paired frame by frame, with 95% intervals from a
  moving-block bootstrap (blocks of 32 frames). Trained models: 3 seeds.

## Results

ViT-S, streaming unless marked, mean over 3 seeds for trained models (Kaggle, Tesla T4).

*[Once the ViT-L run is done: add a second table (ViT-L, one seed) and one bullet saying whether each finding below holds for the larger model.]*

| Method | Bonn AbsRel ↓ | Bonn δ1 ↑ | TUM AbsRel ↓ | TUM δ1 ↑ |
| --- | --- | --- | --- | --- |
| Offline (reference) | 0.075 | 0.972 | 0.107 | 0.899 |
| Offline with causal mask | 0.115 | 0.908 | 0.143 | 0.789 |
| Streaming, zero-shot | 0.105 | 0.922 | 0.137 | 0.811 |
| Streaming, fine-tuned causal | 0.101 | 0.915 | 0.139 | 0.806 |
| Streaming, fine-tuned control | 0.101 | 0.921 | 0.138 | 0.806 |
| **Streaming, distilled** | **0.098** | **0.936** | **0.132** | **0.828** |

- **The streaming drop is real** on both datasets: AbsRel +0.030 [+0.023, +0.040] on Bonn and +0.030 [+0.020, +0.039] on TUM.
- **Causality explains it, not drift.** The offline model with a causal mask is as bad as streaming, and the
  per-frame error does not grow over time.
- **More memory helps steadily:** Bonn δ1 goes from 0.775 with 1 cached frame to 0.923 with 31.
- **Causal fine-tuning does not help more than the control:** causal − control = −0.0002 [−0.0026, +0.0030] on Bonn,
  and every seed's interval includes 0. Both gain a little on Bonn and nothing on TUM.
- **Distillation helps on both datasets:** −0.0073 [−0.0114, −0.0029] AbsRel on Bonn and −0.0048 [−0.0080, −0.0015]
  on TUM against zero-shot streaming, and it beats the ground-truth fine-tune on both. It closes about a quarter of
  the gap to offline; the rest is information a causal model cannot see.
- **Speed on a T4 (ViT-S):** streaming 10.4 frames/s with 0.97 GB of GPU memory, offline 7.9 frames/s with 4.6 GB.

## Differences from the paper

- **Benchmark:** 11 videos from Bonn and TUM RGB-D (indoor, Kinect), not the paper's full benchmark; no ScanNet,
  where the authors measured the streaming drop.
- **Flicker:** we measure `tce` instead of the paper's TAE. TAE warps each predicted depth map into the next
  frame using the camera's motion (poses) and measures how badly the two disagree. `tce` skips the warping: at
  each pixel it compares the predicted depth change between two consecutive frames with the sensor's depth change.
  It is simpler and needs no poses, but camera motion also counts as change. The paper reports TAE on static
  ScanNet scenes; our Bonn videos contain moving people, where warping with the camera motion alone is wrong.
- **Model size:** all results use ViT-S (28M parameters); the paper's headline numbers use ViT-L (382M).
  *[Once the ViT-L run is done: "ViT-S with 3 seeds, and ViT-L with one seed."]*
- **Training:** short fine-tunes (1500 steps, clips of 16 frames at 280 px) of the temporal layers only, on Bonn,
  which is also one of the test datasets. TUM is the cross-dataset check.

## Important links

- Paper: [https://arxiv.org/abs/2501.12375](https://arxiv.org/abs/2501.12375)
- Original implementation: [https://github.com/DepthAnything/Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything)
- Our results and weights: [https://huggingface.co/Pascaline1/vda-streaming-results](https://huggingface.co/Pascaline1/vda-streaming-results)
- Bonn RGB-D Dynamic dataset: [https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/)
- TUM RGB-D dataset: [https://cvg.cit.tum.de/data/datasets/rgbd-dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)

## License

The code is released for the course. The ViT-L weights we trained derive from Video-Depth-Anything-Large
(CC-BY-NC-4.0, non-commercial); the ViT-S weights derive from Video-Depth-Anything-Small (Apache-2.0).

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{video_depth_anything,
  title   = {Video Depth Anything: Consistent Depth Estimation for Super-Long Videos},
  author  = {Chen, Sili and Guo, Hengkai and Zhu, Shengnan and Zhang, Feihu and Huang, Zilong and Feng, Jiashi and Kang, Bingyi},
  journal = {arXiv:2501.12375},
  year    = {2025}
}
```
