# Released PAIRS Checkpoints (`EQ12-v2` — Final Paper Version)

All 24 checkpoints (8 benchmarks × 3 training seeds) are trained with the unified Section 4.3 Eq. (12) Cauchy pairwise causal loss on CPU, using zero hidden regime labels and calibrated OOD-guarded abstention.

| Task | Seed | Scale | Angle (deg) | Gate $\tau$ | Cal. AUROC | Size | Path |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `pusht` | 0 | 2.02 | -0.1 | 0.65 | 0.967 | 138 KB | `pusht/seed0/adapter.pt` |
| `pusht` | 1 | 2.04 | -1.3 | 0.50 | 0.957 | 138 KB | `pusht/seed1/adapter.pt` |
| `pusht` | 2 | 2.02 | +0.4 | 0.35 | 0.961 | 138 KB | `pusht/seed2/adapter.pt` |
| `PushCube` | 0 | 0.50 | +1.0 | 1.01 | 0.500 | 660 KB | `PushCube/seed0/adapter.pt` |
| `PushCube` | 1 | 0.26 | +2.4 | 1.01 | 0.481 | 660 KB | `PushCube/seed1/adapter.pt` |
| `PushCube` | 2 | 0.50 | +1.0 | 1.01 | 0.493 | 660 KB | `PushCube/seed2/adapter.pt` |
| `Door` | 0 | 0.88 | +55.0 | 1.01 | 0.249 | 1772 KB | `Door/seed0/adapter.pt` |
| `Door` | 1 | 0.59 | +55.4 | 1.01 | 0.188 | 1771 KB | `Door/seed1/adapter.pt` |
| `Door` | 2 | 0.60 | +44.7 | 1.01 | 0.382 | 1773 KB | `Door/seed2/adapter.pt` |
| `drawer-open-v2` | 0 | 1.26 | -62.1 | 0.30 | 0.875 | 136 KB | `drawer-open-v2/seed0/adapter.pt` |
| `drawer-open-v2` | 1 | 1.41 | -52.5 | 0.25 | 0.844 | 136 KB | `drawer-open-v2/seed1/adapter.pt` |
| `drawer-open-v2` | 2 | 1.43 | -49.6 | 0.15 | 0.906 | 136 KB | `drawer-open-v2/seed2/adapter.pt` |
| `button-press-v2` | 0 | 1.02 | -30.1 | 0.60 | 0.953 | 136 KB | `button-press-v2/seed0/adapter.pt` |
| `button-press-v2` | 1 | 1.02 | -30.0 | 0.55 | 0.953 | 136 KB | `button-press-v2/seed1/adapter.pt` |
| `button-press-v2` | 2 | 1.02 | -30.2 | 0.55 | 0.953 | 136 KB | `button-press-v2/seed2/adapter.pt` |
| `reacher` | 0 | 1.97 | +0.5 | 1.01 | 0.722 | 139 KB | `reacher/seed0/adapter.pt` |
| `reacher` | 1 | 1.99 | +3.6 | 0.70 | 0.732 | 139 KB | `reacher/seed1/adapter.pt` |
| `reacher` | 2 | 1.97 | -1.5 | 0.80 | 0.705 | 139 KB | `reacher/seed2/adapter.pt` |
| `tworoom` | 0 | 1.76 | -1.3 | 0.15 | 0.500 | 407 KB | `tworoom/seed0/adapter.pt` |
| `tworoom` | 1 | 1.90 | +0.1 | 0.80 | 0.789 | 407 KB | `tworoom/seed1/adapter.pt` |
| `tworoom` | 2 | 1.79 | +0.1 | 0.90 | 0.835 | 407 KB | `tworoom/seed2/adapter.pt` |
| `cube` | 0 | 1.92 | -8.9 | 0.70 | 0.559 | 618 KB | `cube/seed0/adapter.pt` |
| `cube` | 1 | 1.94 | -3.4 | 0.80 | 0.540 | 616 KB | `cube/seed1/adapter.pt` |
| `cube` | 2 | 1.59 | -2.1 | 0.20 | 0.563 | 617 KB | `cube/seed2/adapter.pt` |

Total checkpoint size: **11.73 MB** across 24 files. Verify integrity with `cd checkpoints && sha256sum -c SHA256SUMS`.
