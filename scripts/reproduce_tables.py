#!/usr/bin/env python3
"""Print Table 1 (shifted) and Appendix Table S2 (nominal) from archived evaluation results."""
from __future__ import annotations

import json
from pathlib import Path

from pairs import ALL_TASKS


def main() -> None:
    summary = json.loads(Path("results/final_8task_summary.json").read_text())
    print(f"{'Task':16s} | {'Shifted (%)':13s} | {'Nominal (%)':13s} | {'Gate AUROC':10s} | {'kappa(M)':8s}")
    print("-" * 74)
    for task in ALL_TASKS:
        t = summary["tasks"][task]
        print(
            f"{task:16s} | {t['shifted_mean']:5.1f} ± {t['shifted_std']:4.1f} | "
            f"{t['nominal_mean']:5.1f} ± {t['nominal_std']:4.1f} | "
            f"{t['auroc_cal_mean']:10.3f} | {t['kappa_mean']:8.2f}"
        )
    print("-" * 74)
    print(f"{'8-Task Average':16s} | {summary['avg_shifted']:13.2f} | {summary['avg_nominal']:13.2f} |")


if __name__ == "__main__":
    main()
