<div align="center">

# PAIRS: Causal Adaptation of World Model Agents through Test-time Paired Action Attribution

**Hanrui Xu<sup>1,2</sup>, Zongji Yu<sup>1,3</sup>, Bo Peng<sup>1,3</sup>, Yingjun Shang<sup>1,3</sup>, Run Liu<sup>1,3</sup>, Chen Gong<sup>3</sup>, Chaochao Lu<sup>1†</sup>**

<sup>1</sup>Shanghai Artificial Intelligence Laboratory &nbsp;·&nbsp; <sup>2</sup>Fudan University &nbsp;·&nbsp; <sup>3</sup>Shanghai Jiao Tong University

[![arXiv](https://img.shields.io/badge/arXiv-2612.06903-b31b1b.svg)](https://arxiv.org/abs/2612.06903)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints%20%26%20Videos-yellow)](https://huggingface.co/OpenCausaLab/PAIRS)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

<p><i>Test-time adaptation of frozen JEPA world-model agents via <b>executed counterfactual action attribution</b> — recovering closed-loop control under dynamics shifts without nominal forgetting or world-model retraining.</i></p>

</div>

---

## Highlights

- **+26.1 pp Closed-Loop Recovery** across 8 control tasks (`43.5% → 69.6%` shifted success) under attenuation, rotation, and actuation delay.
- **Near-Zero Nominal Forgetting**: retains `78.3%` nominal success (within `0.9 pp` of frozen LE-WM `79.2%`) via a zero-label calibrated gate.
- **Zero-Shot Cross-Planner Transfer**: adapters trained on patch-based **LE-WM** transfer directly to object-centric **C-JEPA** (`23.3% → 50.7%` on shifted PushT) with zero retraining.
- **Fast & Lightweight**: single-forward-pass `Sim(d_a)` action adapter (`~0.2 ms` on CPU); all **24 checkpoints** (8 tasks × 3 seeds) total only **11.7 MB**.

<p align="center">
  <img src="assets/pairs_framework.png" width="98%" alt="PAIRS Framework" />
</p>

## Key Results

<p align="center">
  <img src="assets/pusht_pareto_teaser.png" width="47%" alt="PushT Adaptation vs Preservation" />
  <img src="assets/severe_shifts_summary.png" width="49%" alt="Severe Shifts and 8-Task Averages" />
</p>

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

### Closed-Loop Rollouts & Videos

<p align="center">
  <img src="assets/task_rollouts_main.png" width="98%" alt="Closed-Loop Rollouts under Dynamics Shifts" />
</p>

**Watch Full Rollout Videos (Browser Playback on Hugging Face):**
[PushT](https://huggingface.co/OpenCausaLab/PAIRS/blob/main/videos/01_PushT.mp4) ·
[Drawer Open](https://huggingface.co/OpenCausaLab/PAIRS/blob/main/videos/02_Drawer_Open.mp4) ·
[Button Press](https://huggingface.co/OpenCausaLab/PAIRS/blob/main/videos/03_Button_Press.mp4) ·
[Reacher](https://huggingface.co/OpenCausaLab/PAIRS/blob/main/videos/04_Reacher.mp4) ·
[TwoRoom](https://huggingface.co/OpenCausaLab/PAIRS/blob/main/videos/05_TwoRoom.mp4) ·
[OGBench Cube](https://huggingface.co/OpenCausaLab/PAIRS/blob/main/videos/06_OGBench_Cube.mp4)

## Quick Start

```bash
git clone https://github.com/OpenCausaLab/PAIRS.git
cd PAIRS
pip install -e ".[dev]"
pytest -v
```

Wrap any frozen world-model planner in 3 lines:

```python
from pairs import load_adapter

adapter = load_adapter("checkpoints/pusht/seed0/adapter.pt")
adapted_plan = adapter.adapt_physical_plan(raw_feature, base_plan)  # (H, d_a), ~0.2 ms on CPU
```

Reproduce paper tables or inspect all 24 released checkpoints:

```bash
python scripts/reproduce_tables.py
python scripts/inspect_checkpoints.py
```

<details>
<summary><b>Model Zoo (24 Pretrained Checkpoints) & Zero-Shot C-JEPA Transfer</b></summary>

All 24 checkpoints are included in [`checkpoints/`](checkpoints/CHECKPOINTS.md) and mirrored on [Hugging Face](https://huggingface.co/OpenCausaLab/PAIRS).

| Task | Shift | Shifted (%) | Nominal (%) | $\Delta$ vs. Frozen | Checkpoints |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **PushT** | Attenuation ($0.5\times$) | **66.7** | 69.3 | **+56.7** | [Local](checkpoints/pusht) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/pusht) |
| **PushCube** | Delay (2 steps) | **93.3** | **93.3** | +0.0 | [Local](checkpoints/PushCube) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/PushCube) |
| **Door** | Rotation ($42^\circ$) | **90.0** | **85.0** | +0.0 | [Local](checkpoints/Door) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/Door) |
| **Drawer Open** | Rotation ($30^\circ$) | **80.0** | 63.3 | **+65.0** | [Local](checkpoints/drawer-open-v2) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/drawer-open-v2) |
| **Button Press** | Rotation ($30^\circ$) | **56.7** | **95.0** | **+56.7** | [Local](checkpoints/button-press-v2) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/button-press-v2) |
| **Reacher** | Attenuation ($0.5\times$) | 32.2 | **74.4** | **+5.5** | [Local](checkpoints/reacher) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/reacher) |
| **TwoRoom** | Attenuation ($0.5\times$) | **65.6** | **72.2** | **+18.9** | [Local](checkpoints/tworoom) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/tworoom) |
| **OGBench Cube** | Attenuation ($0.5\times$) | 72.2 | 73.3 | **+5.5** | [Local](checkpoints/cube) / [HF](https://huggingface.co/OpenCausaLab/PAIRS/tree/main/checkpoints/cube) |

**Zero-Shot Cross-Planner Transfer (LE-WM $\to$ C-JEPA on Shifted PushT):** `23.3% → 50.7%` across 3 independent collections (`54.0%`, `42.0%`, `56.0%` vs. `26.0%`, `22.0%`, `22.0%`).

</details>

<details>
<summary><b>Training Your Own Adapters & Repository Layout</b></summary>

Train and calibrate all 8 tasks × 3 seeds in under 1 minute on CPU:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python scripts/train.py --data-root /path/to/collections --tasks all --seeds 0 1 2 --out-dir outputs/checkpoints
```

- `pairs/` — `LieGroupPolicyAdapter`, `GuardedLieEnsemble`, pairwise Cauchy loss, SVD projection, and trainer.
- `scripts/` — CLI entrypoints for training, table reproduction, checkpoint inspection, and inference demo.
- `checkpoints/` — All 24 verified adapters + `SHA256SUMS` + [`CHECKPOINTS.md`](checkpoints/CHECKPOINTS.md).
- `results/` — Archived closed-loop evaluation JSON summaries.

</details>

## Citation

```bibtex
@article{xu2026pairs,
  title         = {PAIRS: Causal Adaptation of World Model Agents through Test-time Paired Action Attribution},
  author        = {Xu, Hanrui and Yu, Zongji and Peng, Bo and Shang, Yingjun and Liu, Run and Gong, Chen and Lu, Chaochao},
  journal       = {arXiv preprint arXiv:2612.06903},
  year          = {2026},
  eprint        = {2612.06903},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.06903}
}
```

## License

Released under the [MIT License](LICENSE). Built upon [LE-WM](https://github.com/lucas-maes/le-wm), [C-JEPA](https://github.com/facebookresearch/c-jepa), [ManiSkill](https://github.com/haosulab/ManiSkill), [RoboSuite](https://github.com/ARISE-Initiative/robosuite), [Meta-World](https://github.com/Farama-Foundation/Metaworld), [DMControl](https://github.com/google-deepmind/dm_control), and [OGBench](https://github.com/seohongpark/ogbench).
