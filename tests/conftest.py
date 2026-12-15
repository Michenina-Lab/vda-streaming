import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def official():
    from vda_streaming.setup import setup_official_repo
    return setup_official_repo(ROOT / "third_party" / "Video-Depth-Anything")


def randomize_temporal(model, seed=0):
    """The temporal layers are zero-initialised (identity); give them random weights."""
    import torch
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.head.motion_modules.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    return model
