#!/usr/bin/env python3
"""Train and calibrate PAIRS adapters across any subset of the 8 benchmarks on CPU."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from pairs import ALL_TASKS, train_and_calibrate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PAIRS (Eq. 12 Cauchy Lie-group adapter) on CPU.")
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Path to paired-execution collections directory (<data_root>/<task>/<role>/{nominal,shifted}/*.npz).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["all"],
        help=f"Tasks to train ('all' or any subset of: {', '.join(ALL_TASKS)}).",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], help="Training seeds.")
    parser.add_argument("--members", type=int, default=5, help="Bootstrap ensemble size.")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"), help="Output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tasks = ALL_TASKS if "all" in args.tasks else args.tasks
    t0 = time.monotonic()
    for task in tasks:
        rows = []
        for seed in args.seeds:
            sv = train_and_calibrate(
                data_root=args.data_root,
                task=task,
                seed=seed,
                members=args.members,
                out_dir=args.out_dir,
            )
            ch, g2 = sv["chosen"], sv["global_2d"]
            rows.append(
                f"s{seed}(scale={g2['scale']:.2f}, ang={g2['angle_deg']:+.1f}deg, "
                f"tau={ch['tau']}, auc={sv['auroc_cal']:.3f})"
            )
        print(f"{task:16s} | " + " | ".join(rows), flush=True)
    print(f"\nCompleted {len(tasks)} task(s) x {len(args.seeds)} seed(s) in {time.monotonic() - t0:.1f}s.")


if __name__ == "__main__":
    main()
