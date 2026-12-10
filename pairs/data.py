"""Benchmark specifications and paired-execution NPZ dataset loader."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Union

import numpy as np

ALL_TASKS = [
    "pusht",
    "PushCube",
    "Door",
    "drawer-open-v2",
    "button-press-v2",
    "reacher",
    "tworoom",
    "cube",
]

TASK_SPECS: Dict[str, Dict[str, int]] = {
    "pusht": {"chunk_len": 25, "action_dim": 2},
    "reacher": {"chunk_len": 25, "action_dim": 2},
    "tworoom": {"chunk_len": 25, "action_dim": 2},
    "cube": {"chunk_len": 25, "action_dim": 5},
    "PushCube": {"chunk_len": 5, "action_dim": 4},
    "Door": {"chunk_len": 5, "action_dim": 7},
    "drawer-open-v2": {"chunk_len": 5, "action_dim": 4},
    "button-press-v2": {"chunk_len": 5, "action_dim": 4},
}


def load_task_split(
    data_root: Union[str, Path],
    task: str,
    role: str,
    chunk_len: int | None = None,
    prefix_len: int = 5,
) -> Dict[str, np.ndarray]:
    """Load paired counterfactual contexts (nominal + shifted) for a task split.

    Expected directory layout:
        <data_root>/<task>/<role>/{nominal,shifted}/*.npz

    Each `.npz` file stores:
      - `feature`: `(F,)` prefix context embedding
      - `commands`: `(K + 1, T, d_a)` executed branch action sequences
        (branch 0 = base planner action; branches 1..K-1 = alternative branches;
        final branch K = repeated identity reference excluded from training)
      - `utilities`: `(K + 1,)` continuous progress / return outcomes
      - `successes`: `(K + 1,)` binary terminal success indicators
      - `seed`: integer starting-state group identifier
    """
    if chunk_len is None:
        chunk_len = TASK_SPECS[task]["chunk_len"]
    task_dir = Path(data_root) / task / role
    if not task_dir.exists():
        raise FileNotFoundError(f"Task split directory not found: {task_dir}")

    feats, base_acts, cand_acts, utils, succs, groups, conds = [], [], [], [], [], [], []
    for cond_id, cond_name in enumerate(["nominal", "shifted"]):
        cond_dir = task_dir / cond_name
        if not cond_dir.exists():
            continue
        for p in sorted(cond_dir.glob("*.npz")):
            with np.load(p, allow_pickle=False) as d:
                cmds = np.asarray(d["commands"], dtype=np.float32)
                k = cmds.shape[0] - 1  # drop trailing repeated reference branch
                chunk = np.nan_to_num(cmds[:k, prefix_len : prefix_len + chunk_len, :].copy(), nan=0.0)
                feats.append(np.asarray(d["feature"], dtype=np.float32))
                base_acts.append(chunk[0])
                cand_acts.append(chunk)
                utils.append(np.asarray(d["utilities"][:k], dtype=np.float32))
                succs.append(np.asarray(d["successes"][:k], dtype=bool))
                groups.append(int(d["seed"]))
                conds.append(cond_id)

    if not feats:
        raise ValueError(f"No .npz collection files found under {task_dir}")

    return {
        "features": np.stack(feats, axis=0),
        "base_actions": np.stack(base_acts, axis=0),
        "cand_actions": np.stack(cand_acts, axis=0),
        "utilities": np.stack(utils, axis=0),
        "successes": np.stack(succs, axis=0),
        "groups": np.asarray(groups, dtype=np.int64),
        "conditions": np.asarray(conds, dtype=np.int64),
    }
