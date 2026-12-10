"""Structured SVD context standardization and projection for PAIRS."""
from __future__ import annotations

from typing import Dict

import numpy as np


def fit_context_projection(
    x: np.ndarray,
    action_dim: int,
    visual_rank: int = 2,
    fallback_dim: int = 16,
) -> Dict[str, np.ndarray]:
    """Fit standardization and structured SVD projection strictly on training contexts."""
    x = np.asarray(x, dtype=np.float32)
    feat_dim = x.shape[1]
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-3] = 1.0
    z = (x - mean) / std

    columns = []
    matched = False
    for n_blocks, tail in [(9, 7 * action_dim + 5), (4, 2 * action_dim + 5)]:
        vdim, rem = divmod(feat_dim - tail, n_blocks)
        if rem == 0 and vdim == 192:
            for b in range(n_blocks):
                begin, end = b * vdim, (b + 1) * vdim
                _, _, vh = np.linalg.svd(z[:, begin:end], full_matrices=False)
                for vec in vh[: min(visual_rank, max(1, len(x) - 1))]:
                    col = np.zeros(feat_dim, dtype=np.float32)
                    col[begin:end] = vec
                    columns.append(col)
            for idx in range(n_blocks * vdim, feat_dim):
                col = np.zeros(feat_dim, dtype=np.float32)
                col[idx] = 1.0
                columns.append(col)
            matched = True
            break

    if not matched:
        tail = min(2 * action_dim + 5, feat_dim // 2)
        prefix_dim = feat_dim - tail
        _, _, vh = np.linalg.svd(z[:, :prefix_dim], full_matrices=False)
        k = min(fallback_dim, max(1, len(x) - 1), prefix_dim)
        for vec in vh[:k]:
            col = np.zeros(feat_dim, dtype=np.float32)
            col[:prefix_dim] = vec
            columns.append(col)
        for idx in range(prefix_dim, feat_dim):
            col = np.zeros(feat_dim, dtype=np.float32)
            col[idx] = 1.0
            columns.append(col)

    components = np.stack(columns, axis=1).astype(np.float32)
    projected = z @ components
    pstd = projected.std(axis=0)
    pstd[pstd < 1e-3] = 1.0
    return {
        "mean": mean,
        "std": std,
        "components": components,
        "projected_std": pstd,
    }


def apply_context_projection(x: np.ndarray, proj: Dict[str, np.ndarray]) -> np.ndarray:
    """Project raw context features using a fitted projection dictionary."""
    z = (np.asarray(x, dtype=np.float32) - proj["mean"]) / proj["std"]
    return ((z @ proj["components"]) / proj["projected_std"]).astype(np.float32)
