# PAIRS: Causal Adaptation of World Model Agents through Test-time Paired Action Attribution

Official code and pretrained adapter checkpoints for **PAIRS** (*Causal Adaptation of World Model Agents through Test-time Paired Action Attribution*).

- **GitHub:** https://github.com/OpenCausaLab/PAIRS
- **Pretrained Checkpoints (Hugging Face):** https://huggingface.co/OpenCausaLab/PAIRS

**Authors:** Hanrui Xu, Zongji Yu, Bo Peng, Yingjun Shang, Run Liu, Chen Gong, Chaochao Lu

<p align="center">
  <img src="assets/pusht_pareto_teaser.png" width="48%" alt="PushT Adaptation vs Preservation" />
  <img src="assets/severe_shifts_summary.png" width="49%" alt="Severe Shifts and 8-Task Averages" />
</p>

---

## Overview

When environment dynamics change at deployment time (action attenuation, rotation, or actuation delay), updating a world model solely on factual transition error often suffers from objective mismatch and nominal forgetting. **PAIRS** keeps the pretrained world model and base planner frozen and trains a lightweight continuous action adapter on **executed counterfactual supervision**:

1. **Exact Pairwise Causal Loss (Sec. 4.3, Eq. 12):** Compares measured task outcomes across alternative action branches executed from the same restored decision context using a heavy-tailed Cauchy policy density over $\mathrm{Sim}(d_a) = \mathbb{R}_+ \times \mathrm{SO}(d_a)$ plus a zero-DC-gain temporal residual filter, restricted automatically to empirically excited action channels.
2. **Zero-Label Empirical-Bayes Gate:** Learns *when* to intervene strictly from observable operator rescue/harm contrasts without hidden nominal/shifted regime labels.
3. **Calibrated OOD-Guarded Abstention:** Uses a 5-member bootstrap lower confidence bound and support-radius guard so the adapter abstains cleanly whenever base control is already reliable or dynamics remain nominal.
4. **Single-Forward-Pass Reuse & Cross-Planner Transfer:** At deployment time, PAIRS corrects planned action chunks in one forward pass (~0.2 ms on CPU) and transfers zero-shot across world-model architectures (e.g., LE-WM $\to$ C-JEPA).

---

## Benchmark Results (8 Continuous-Control Tasks, 3 Seeds)

All 24 released checkpoints (`checkpoints/<task>/seed{0,1,2}/adapter.pt`, 11.7 MB total) correspond directly to the final paper results below (shared frozen LE-WM backbone and CEM planner):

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

---

## Installation

Python $\ge$ 3.10 is required. Training and adapter inference run fast on CPU without a GPU:

```bash
git clone https://github.com/OpenCausaLab/PAIRS.git
cd PAIRS
pip install -e ".[dev]"
```

---

## Quick Start

### 1. Verify Checkpoints & Run Smoke Inference

```bash
# Verify SHA256 integrity of all 24 released checkpoints
(cd checkpoints && sha256sum -c SHA256SUMS)

# Inspect learned Sim(d_a) operators, condition numbers kappa(M), AUROCs, and run forward-pass checks
python scripts/inspect_checkpoints.py

# Print archived 8-task Shifted / Nominal tables
python scripts/reproduce_tables.py

# Minimal single-forward-pass planner wrapper example
python scripts/demo_inference.py

# Run unit & release verification tests
pytest -v
```

### 2. Wrap Any Frozen World-Model Planner

```python
import numpy as np
from pairs import load_adapter

adapter = load_adapter("checkpoints/pusht/seed0/adapter.pt")

# At control time: base_plan has shape (H, action_dim) in physical action units;
# raw_feature is the prefix context vector from the frozen encoder + executed prefix.
adapted_plan = adapter.adapt_physical_plan(raw_feature, base_plan)
```

### 3. Train & Calibrate PAIRS from Paired Execution Pools (CPU)

Given paired counterfactual collection splits laid out as `<data_root>/<task>/{fit,calibration}/{nominal,shifted}/*.npz`:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python scripts/train.py \
  --data-root /path/to/collections \
  --tasks all \
  --seeds 0 1 2 \
  --out-dir outputs/checkpoints
```

All 8 tasks $\times$ 3 seeds train and calibrate end-to-end on CPU in under 1 minute.

---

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
├── assets/                  # Figures for documentation
└── tests/
    └── test_release.py      # Automated test suite
```

See [checkpoints/CHECKPOINTS.md](checkpoints/CHECKPOINTS.md) for the full per-seed table of learned operators, gate thresholds, and calibration AUROCs.

---

## Citation

If you find PAIRS useful in your research, please cite:

```bibtex
@article{xu2026pairs,
  title   = {PAIRS: Causal Adaptation of World Model Agents through Test-time Paired Action Attribution},
  author  = {Xu, Hanrui and Yu, Zongji and Peng, Bo and Shang, Yingjun and Liu, Run and Gong, Chen and Lu, Chaochao},
  year    = {2026}
}
```

## License

Original PAIRS code and adapter checkpoints are released under the [MIT License](LICENSE).
