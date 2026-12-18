"""Load the results and fine-tuned weights of a finished run, instead of recomputing them.

A source is either a Hugging Face model repository, written ``"hf://<user>/<repo>"``,
whose files are stored per encoder (``vits/results.pkl``, ``vits/temporal_causal_vits_s0.pth``,
...), or a local folder, e.g. ``"/kaggle/input/"`` with finished Kaggle runs
attached as inputs. Downloading a public repository needs no login. Uploading
is done by hand on the Hugging Face website, so no token is ever needed here.
"""

from __future__ import annotations

import pickle
import shutil
from pathlib import Path

PATTERNS = ("results.pkl", "single.pkl", "speed_{enc}.csv", "temporal_*_{enc}_s*.pth")


def _files(folder: Path, encoder: str) -> list[Path]:
    found = []
    for pattern in PATTERNS:
        found += folder.rglob(pattern.format(enc=encoder))
    return sorted(p for p in found if p.is_file())


def _n_keys(path: Path) -> int:
    try:
        with open(path, "rb") as f:
            return len(pickle.load(f))
    except Exception:
        return -1


def restore_outputs(source: str, encoder: str, dest: str | Path = "outputs") -> list[str]:
    """Copy the finished run's files for ``encoder`` into ``dest``; returns their names.

    If several ``results.pkl`` (or ``single.pkl``) are found, e.g. two attached
    Kaggle runs, the one with the most entries is kept: a later run that loaded
    an earlier one contains all of its results.
    """
    if source.startswith("hf://"):
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(source[len("hf://"):], allow_patterns=[f"{encoder}/*"]))
    else:
        folder = Path(source)
    files = _files(folder, encoder)
    if not files:
        raise FileNotFoundError(f"No results or weights for {encoder!r} in {source}.")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    chosen: dict[str, Path] = {}
    for p in files:
        best = chosen.get(p.name)
        if best is None or (p.suffix == ".pkl" and _n_keys(p) > _n_keys(best)):
            chosen[p.name] = p
    for name, p in chosen.items():
        shutil.copy(p, dest / name)
    return sorted(chosen)
