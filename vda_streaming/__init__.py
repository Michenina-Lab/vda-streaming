"""Helpers for the course project on streaming Video Depth Anything.

The official model code is not copied here. ``setup.setup_official_repo`` clones
the official repository at a pinned commit and puts it on ``sys.path``; every
other module imports the model, the loss and the transforms from there.
"""

import os

# Lets PyTorch grow GPU memory segments instead of fragmenting them (must be set
# before CUDA starts; it has no effect on the results).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

__version__ = "0.1.0"
