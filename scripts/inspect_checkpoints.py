#!/usr/bin/env python3
"""Load and inspect all 24 released PAIRS checkpoints (operator geometry, conditioning, smoke inference)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pairs import ALL_TASKS, TASK_SPECS, load_adapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and smoke-test released PAIRS checkpoints.")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()

    print(f"{'Task':16s} | {'Dim':3s} | {'Scale':5s} | {'Angle':7s} | {'kappa(M)':8s} | {'AUROC':6s} | {'Taus'}")
    print("-" * 80)
    rng = np.random.default_rng(0)

    for task in ALL_TASKS:
        scales, angles, kappas, aurocs, taus = [], [], [], [], []
        dim = TASK_SPECS[task]["action_dim"]
        chunk = TASK_SPECS[task]["chunk_len"]
        for seed in (0, 1, 2):
            ckpt = args.ckpt_dir / task / f"seed{seed}" / "adapter.pt"
            ens = load_adapter(ckpt)
            M = ens.global_operator()
            sv = np.linalg.svd(M, compute_uv=False)
            kappas.append(float(sv[0] / max(sv[-1], 1e-8)))
            scales.append(float(ens.saved["global_2d"]["scale"]))
            angles.append(float(ens.saved["global_2d"]["angle_deg"]))
            aurocs.append(float(ens.saved["auroc_cal"]))
            taus.append(round(float(ens.gate_threshold), 2))

            # Single-forward-pass smoke check
            feat_dim = ens.projection["mean"].shape[0]
            dummy_feat = rng.standard_normal(feat_dim).astype(np.float32)
            dummy_plan = np.clip(rng.standard_normal((chunk, dim)).astype(np.float32), -1.0, 1.0)
            adapted = ens.adapt_physical_plan(dummy_feat, dummy_plan)
            assert adapted.shape == dummy_plan.shape
            assert np.all(np.isfinite(adapted))

        print(
            f"{task:16s} | {dim:2d}D | {np.mean(scales):5.2f} | {np.mean(angles):+6.1f}° | "
            f"{np.mean(kappas):8.2f} | {np.mean(aurocs):6.3f} | {taus}"
        )


if __name__ == "__main__":
    main()
