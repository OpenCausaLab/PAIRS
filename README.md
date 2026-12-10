# PAIRS: Causal Adaptation of World Model Agents through Test-time Paired Action Attribution

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Pretrained%20Checkpoints-yellow)](https://huggingface.co/OpenCausaLab/PAIRS)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

Official implementation and pretrained adapter checkpoints for **PAIRS: Causal Adaptation of World Model Agents through Test-time Paired Action Attribution**.

**Authors:** Hanrui Xu, Zongji Yu, Bo Peng, Yingjun Shang, Run Liu, Chen Gong, Chaochao Lu

All 24 pretrained action-adapter checkpoints across **8 control tasks** (3 training seeds each, 11.73 MB total) are available on Hugging Face: [OpenCausaLab/PAIRS](https://huggingface.co/OpenCausaLab/PAIRS).

![PAIRS Framework](assets/pairs_framework.png)
*Overview of the PAIRS framework: from a restored decision context, the frozen AWM-based agent executes alternative action branches under test-time dynamics shifts, attributes their measured task outcomes via paired comparisons, and updates a lightweight action adapter with a calibrated gate while keeping the pretrained world model and base planner fixed.*

## Overview

When environment dynamics shift at test time (action attenuation, coordinate rotation, or actuation delay), updating a world model solely on factual transition error often suffers from objective mismatch and nominal forgetting. **PAIRS** formulates test-time adaptation through the potential outcomes framework and introduces four modular components:

1. **Executed Counterfactual Attribution**:
   - Restores the shared decision context to execute alternative candidate action sequences under the live shifted dynamics and directly measures their task outcomes.
   - Differencing alternative branches within the same restored context cancels initial-state difficulty variance, isolating action-induced causal effects without assuming hidden regime labels.
2. **Pairwise Causal Action Adapter (Sec. 4.3, Eq. 12)**:
   - Trains a lightweight continuous action adapter over the similarity Lie group $\mathrm{Sim}(d_a) = \mathbb{R}_+ \times \mathrm{SO}(d_a)$ with a zero-DC-gain temporal residual filter, restricted automatically to empirically excited action channels.
   - Optimizes the exact pairwise probability-ratio causal loss using a heavy-tailed Cauchy policy density combined with task-preservation regularization.
3. **Zero-Label Empirical-Bayes Gate & Calibrated Abstention**:
   - Learns *when* to intervene strictly from observable operator rescue/harm contrasts without nominal/shifted condition labels.
   - Combines a 5-member bootstrap lower confidence bound with an OOD support-radius guard so the adapter abstains cleanly whenever base control is already reliable or dynamics remain nominal.
4. **Single-Forward-Pass Reuse & Zero-Shot Cross-Planner Transfer**:
   - Corrects planned action chunks in one forward pass (~0.2 ms on CPU) without repeating alternative executions at deployment.
   - Because adaptation is isolated at the shared action interface, adapters trained with LE-WM transfer zero-shot to object-centric C-JEPA without retraining.

![Causal Formulation and Test-Time Adaptation Paradigms](assets/motivation.png)
*Causal formulation and comparison of test-time adaptation paradigms: **(a)** under dynamics $D_t$, action $A_t$ affects realized state $S_{t+1}$ and task outcome $Y_t$; **(b.1)** existing methods update the AWM from factual transition buffers, whereas **(b.2)** PAIRS attributes paired outcomes of alternative actions from a shared context to update the action adapter.*

![Train- and Test-Time Dynamics Across Eight Control Tasks](assets/dynamic_shift_8tasks.png)
*Train- and test-time dynamics across the eight evaluated control tasks spanning 2D, 4D, 5D, and 7D action spaces (command attenuation by $0.5\times$, two-command actuation delay, and $30^\circ$/$42^\circ$ coordinate rotations).*

## Model Zoo

All 24 pretrained checkpoints are hosted in both this repository (`checkpoints/`) and [OpenCausaLab/PAIRS](https://huggingface.co/OpenCausaLab/PAIRS). Reported numbers are final-step success rates (%) averaged over 3 training seeds under the shared frozen LE-WM backbone and CEM planner.

### Per-Task Pretrained Adapters

| Task | Action Dim | Dynamics Shift | Shifted (%) | Nominal (%) | $\Delta$ vs. Frozen | Cal. AUROC | Size (3 seeds) | Checkpoints |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **PushT** | 2D | Attenuation ($0.5\times$) | **66.7** | 69.3 | **+56.7** | 0.962 | 0.41 MB | [Local](checkpoints/pusht) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/pusht) |
| **PushCube** | 4D | Delay (2 steps) | **93.3** | **93.3** | +0.0 | — (abstains) | 1.98 MB | [Local](checkpoints/PushCube) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/PushCube) |
| **Door** | 7D | Rotation ($42^\circ$) | **90.0** | **85.0** | +0.0 | — (abstains) | 5.32 MB | [Local](checkpoints/Door) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/Door) |
| **Drawer Open** | 4D | Rotation ($30^\circ$) | **80.0** | **63.3** | **+65.0** | 0.875 | 0.41 MB | [Local](checkpoints/drawer-open-v2) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/drawer-open-v2) |
| **Button Press** | 4D | Rotation ($30^\circ$) | **56.7** | **95.0** | **+56.7** | 0.953 | 0.41 MB | [Local](checkpoints/button-press-v2) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/button-press-v2) |
| **Reacher** | 2D | Attenuation ($0.5\times$) | 32.2 | **74.4** | **+5.5** | 0.720 | 0.42 MB | [Local](checkpoints/reacher) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/reacher) |
| **TwoRoom** | 2D | Attenuation ($0.5\times$) | **65.6** | **72.2** | **+18.9** | 0.708 | 1.22 MB | [Local](checkpoints/tworoom) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/tworoom) |
| **OGBench Cube** | 5D | Attenuation ($0.5\times$) | 72.2 | 73.3 | **+5.5** | 0.554 | 1.85 MB | [Local](checkpoints/cube) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/cube) |
| **8-Task Average** | — | — | **69.6** | **78.3** | **+26.1** | — | **11.73 MB** | [All Checkpoints](checkpoints/CHECKPOINTS.md) |

### Main Benchmark Comparison (8 Control Tasks, 3 Seeds)

| Method | PushT | PushCube | Door | Drawer | Button | Reacher | TwoRoom | Cube | **Shf. Avg.** | **Nom. Avg.** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen / LE-WM | 10.0 | **93.3** | **90.0** | 15.0 | 0.0 | 26.7 | 46.7 | 66.7 | 43.5 | **79.2** |
| AdaJEPA | 6.0 | 86.7 | **90.0** | 10.0 | 0.0 | 20.0 | 46.7 | **73.3** | 41.6 | 75.0 |
| Factual FT | 8.7 | **93.3** | 83.3 | 15.0 | 0.0 | 24.4 | 46.7 | 70.0 | 42.7 | 78.1 |
| Do-JEPA-P | 12.0 | **93.3** | 81.7 | 15.0 | 0.0 | 22.2 | 47.8 | 68.9 | 42.6 | 78.4 |
| OpTTA | 30.0 | 90.0 | **90.0** | 15.0 | 0.0 | 20.0 | 53.3 | **73.3** | 46.5 | 71.7 |
| RWR | 36.7 | 78.9 | 83.3 | 40.0 | 25.0 | 32.2 | 47.8 | 68.9 | 51.6 | 68.8 |
| Best-of-N BC | 46.7 | 87.8 | 86.7 | 46.7 | 21.7 | **36.7** | 46.7 | 66.7 | 54.9 | 72.9 |
| **PAIRS (Ours)** | **66.7** | **93.3** | **90.0** | **80.0** | **56.7** | 32.2 | **65.6** | 72.2 | **69.6** | 78.3 |
| $\Delta$ vs. Frozen | **+56.7** | +0.0 | +0.0 | **+65.0** | **+56.7** | **+5.5** | **+18.9** | **+5.5** | **+26.1** | -0.9 |

<p align="center">
  <img src="assets/pusht_pareto_teaser.png" width="48%" alt="PushT Adaptation vs Preservation" />
  <img src="assets/severe_shifts_summary.png" width="49%" alt="Severe Shifts and 8-Task Averages" />
</p>

*Left: adaptation–preservation Pareto frontier on PushT ($\times 0.5$ attenuation), where PAIRS sits alone in the high-recovery, low-forgetting region without hidden regime labels. Right: performance on the hardest attenuation/rotation shifts and overall eight-task averages, with green double-headed arrows highlighting PAIRS's margin over the strongest adapted baseline.*

## Installation

Python $\ge$ 3.10 is required. Both adapter training and single-forward-pass inference run fast on CPU without a GPU:

```bash
# 1. Clone this repository
git clone https://github.com/OpenCausaLab/PAIRS.git
cd PAIRS

# 2. Install package and test dependencies
pip install -e ".[dev]"
```

Verify the installation and checkpoint integrity:

```bash
(cd checkpoints && sha256sum -c SHA256SUMS)
pytest -v
```

## Quick Start

### 1. Inspect Released Checkpoints & Reproduce Paper Tables

```bash
# Inspect learned Sim(d_a) operators, condition numbers kappa(M), gate AUROCs, and forward-pass checks
python scripts/inspect_checkpoints.py

# Print archived 8-task Shifted / Nominal tables
python scripts/reproduce_tables.py

# Minimal single-forward-pass planner wrapper example
python scripts/demo_inference.py
```

### 2. Wrap Any Frozen World-Model Planner

```python
import numpy as np
from pairs import load_adapter

adapter = load_adapter("checkpoints/pusht/seed0/adapter.pt")

# At control time:
#   base_plan:   (H, action_dim) planned chunk in physical action units
#   raw_feature: prefix context vector from the frozen encoder + executed prefix
adapted_plan = adapter.adapt_physical_plan(raw_feature, base_plan)
```

## Training & Calibration

To retrain and calibrate PAIRS adapters from paired counterfactual execution pools, organize `.npz` collections as:

```text
collections/
└── <task>/
    ├── fit/
    │   ├── nominal/*.npz
    │   └── shifted/*.npz
    └── calibration/
        ├── nominal/*.npz
        └── shifted/*.npz
```

Then run the unified CPU training and calibration pipeline (all 8 tasks $\times$ 3 seeds complete in under 1 minute on CPU):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python scripts/train.py \
  --data-root /path/to/collections \
  --tasks all \
  --seeds 0 1 2 \
  --out-dir outputs/checkpoints
```

## Diagnostic Analysis & Visualization

![Causal Mechanism Diagnostics](assets/causal_mechanism_diagnostics.png)
*Diagnostic analysis of counterfactual pairing, zero-label gating, and physical inversion: **(a)** shifted outcome variance decomposed into initial-state vs. action-induced components; **(b)** zero-label gate ROC-AUC separating nominal from shifted contexts relative to chance (`0.50`); **(c)** learned $\mathrm{Sim}(d_a)$ physical inversion on PushT (`×2.03 → 1.01×`) and Button (`−30.1° → −0.1°`) without dynamics labels.*

![Closed-Loop Rollouts under Dynamics Shifts](assets/task_rollouts_main.png)
*Qualitative closed-loop rollouts from matched initial states comparing Frozen / LE-WM, AdaJEPA, Do-JEPA-P, and PAIRS on PushT, PushCube, and Door.*

**Companion Rollout Videos (Browser Playback on Hugging Face):**
[PushT](https://huggingface.co/OpenCausaLab/PAIRS/blob/main/videos/01_PushT.mp4) ·
[PushCube](https://huggingface.co/OpenCausaLab/PAIRS/blob/main/videos/02_PushCube.mp4) ·
[Door](https://huggingface.co/OpenCausaLab/PAIRS/blob/main/videos/03_Door.mp4) ·
[Drawer](https://huggingface.co/OpenCausaLab/PAIRS/blob/main/videos/04_Drawer.mp4) ·
[Button](https://huggingface.co/OpenCausaLab/PAIRS/blob/main/videos/05_Button.mp4) ·
[Reacher](https://huggingface.co/OpenCausaLab/PAIRS/blob/main/videos/06_Reacher.mp4) ·
[TwoRoom](https://huggingface.co/OpenCausaLab/PAIRS/blob/main/videos/07_TwoRoom.mp4) ·
[OGBench Cube](https://huggingface.co/OpenCausaLab/PAIRS/blob/main/videos/08_OGBench_Cube.mp4)

### Zero-Shot Cross-Planner Transfer (LE-WM $\to$ C-JEPA)

Without retraining or additional environment executions, an action adapter trained with patch-based **LE-WM** transfers zero-shot to the object-centric **C-JEPA** planner on shifted PushT:

| Planner | Collection 1 | Collection 2 | Collection 3 | **Avg. (%)** |
| :--- | :---: | :---: | :---: | :---: |
| C-JEPA | 26.0 | 22.0 | 22.0 | 23.3 |
| **C-JEPA + PAIRS (Zero-Shot)** | **54.0** | **42.0** | **56.0** | **50.7** |

## Repository Structure

```text
PAIRS/
├── pairs/
│   ├── adapter.py           # LieGroupPolicyAdapter (Sim(d_a) + zero-DC temporal conv + positivity mask)
│   ├── ensemble.py          # GuardedLieEnsemble (OOD support radius, LCB gate, single-forward-pass inference)
│   ├── losses.py            # Exact Eq. (12) Cauchy pairwise loss, kernel outcome estimator, EB causal gate
│   ├── projection.py        # Structured SVD context standardization and projection
│   ├── data.py              # 8-task benchmark specs and NPZ collection loader
│   └── trainer.py           # Unified 3-stage training and calibration pipeline
├── scripts/
│   ├── train.py             # CLI to train & calibrate PAIRS on CPU
│   ├── inspect_checkpoints.py
│   ├── demo_inference.py
│   └── reproduce_tables.py
├── checkpoints/             # All 24 verified checkpoints (8 tasks x 3 seeds) + fit reports + SHA256SUMS
├── results/                 # Archived closed-loop evaluation summaries (master + per-task JSONs)
├── assets/                  # Figures and qualitative rollouts for documentation
└── tests/
    └── test_release.py      # Automated test suite
```

See [checkpoints/CHECKPOINTS.md](checkpoints/CHECKPOINTS.md) for the complete per-seed table of learned operators, gate thresholds, and calibration AUROCs.

## Citation

If you find PAIRS helpful in your research, please cite:

```bibtex
@article{xu2026pairs,
  title   = {PAIRS: Causal Adaptation of World Model Agents through Test-time Paired Action Attribution},
  author  = {Xu, Hanrui and Yu, Zongji and Peng, Bo and Shang, Yingjun and Liu, Run and Gong, Chen and Lu, Chaochao},
  year    = {2026}
}
```

## License and Acknowledgements

This project is released under the [MIT License](LICENSE). Our experiments build upon [LE-WM](https://github.com/lucas-maes/le-wm), [C-JEPA](https://github.com/facebookresearch/c-jepa), [ManiSkill](https://github.com/haosulab/ManiSkill), [RoboSuite](https://github.com/ARISE-Initiative/robosuite), [Meta-World](https://github.com/Farama-Foundation/Metaworld), [DMControl](https://github.com/google-deepmind/dm_control), and [OGBench](https://github.com/seohongpark/ogbench).
