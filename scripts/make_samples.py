"""Make the README's video samples: input | offline | streaming | streaming distilled.

    python scripts/make_samples.py --video third_party/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 \
        --load-from hf://Pascaline1/vda-streaming-results --out assets/rollercoaster.gif

Needs a GPU for long clips (it runs on CPU too, slowly). The distilled panel is
added when ``--load-from`` provides ``temporal_distill_<encoder>_s0.pth``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vda_streaming.hub import restore_outputs  # noqa: E402
from vda_streaming.inference import load_model, offline_infer, stream_infer  # noqa: E402
from vda_streaming.plots import save_comparison_gif  # noqa: E402
from vda_streaming.setup import download_weights, get_device, setup_official_repo  # noqa: E402


def read_video(path: str, max_frames: int, stride: int) -> np.ndarray:
    cap, frames, i = cv2.VideoCapture(path), [], 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        i += 1
    if not frames:
        raise ValueError(f"Could not read any frame from {path}")
    return np.stack(frames)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--encoder", default="vits")
    p.add_argument("--load-from", default=None, help='e.g. "hf://Pascaline1/vda-streaming-results"')
    p.add_argument("--max-frames", type=int, default=120)
    p.add_argument("--stride", type=int, default=1, help="keep every n-th frame of the video")
    p.add_argument("--input-size", type=int, default=518)
    p.add_argument("--width", type=int, default=320, help="width of each panel in the animation")
    p.add_argument("--fps", type=int, default=12)
    a = p.parse_args()

    setup_official_repo()
    device = get_device()
    ckpt = download_weights(a.encoder)
    frames = read_video(a.video, a.max_frames, a.stride)
    print(f"{len(frames)} frames of {a.video}")

    depths = {"offline": offline_infer(load_model(a.encoder, ckpt, device), frames, device, a.input_size),
              "streaming": stream_infer(load_model(a.encoder, ckpt, device, streaming=True), frames, device,
                                        a.input_size)}
    if a.load_from:
        restore_outputs(a.load_from, a.encoder)
        tw = f"outputs/temporal_distill_{a.encoder}_s0.pth"
        if os.path.exists(tw):
            m = load_model(a.encoder, ckpt, device, streaming=True, temporal_weights=tw)
            depths["streaming, distilled"] = stream_infer(m, frames, device, a.input_size)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_comparison_gif(frames, depths, a.out, fps=a.fps, width=a.width)
    print("Saved", a.out, f"({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
