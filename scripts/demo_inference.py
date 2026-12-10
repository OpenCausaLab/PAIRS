#!/usr/bin/env python3
"""Minimal example: adapt a frozen world-model planner's action sequence in one forward pass."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from pairs import load_adapter


def main() -> None:
    ckpt_path = Path("checkpoints/pusht/seed0/adapter.pt")
    adapter = load_adapter(ckpt_path)

    # Example physical action sequence proposed by a frozen planner (H=25, d_a=2)
    base_plan = np.full((25, 2), 0.25, dtype=np.float32)

    # Raw prefix context feature (in deployment, extracted from the frozen encoder + prefix)
    feat_dim = adapter.projection["mean"].shape[0]
    raw_feature = adapter.projection["mean"].astype(np.float32)

    intervene = bool(adapter.should_intervene(raw_feature)[0])
    adapted_plan = adapter.adapt_physical_plan(raw_feature, base_plan)

    M = adapter.global_operator()
    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"Learned global Sim(2) operator M:\n{np.round(M, 3)}")
    print(f"Gate threshold tau={adapter.gate_threshold:.2f}, intervene={intervene}")
    print(f"Base plan[0]:    {np.round(base_plan[0], 3)}")
    print(f"Adapted plan[0]: {np.round(adapted_plan[0], 3)}")


if __name__ == "__main__":
    main()
