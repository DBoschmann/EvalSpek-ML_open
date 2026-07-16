from __future__ import annotations

import numpy as np


def fuse_feature_blocks(*blocks: np.ndarray) -> np.ndarray:
    arrays = [np.asarray(block, dtype=np.float64) for block in blocks if block is not None]
    if not arrays:
        raise ValueError("At least one feature block is required for fusion.")
    return np.concatenate(arrays, axis=-1)
