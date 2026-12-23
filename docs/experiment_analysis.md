# Experiment Analysis: Version 3 (Dynamic Input Updates, RTX 2050)

## 1. Summary of Findings (NVIDIA GeForce RTX 2050, 4 GB VRAM)
Version 3 extends Version 2 by including **realistic dynamic input updates** (`static_input.copy_(new_input)`) in the CUDA Graph execution path and evaluating three strategies across 20 workload configurations (batch sizes `{1, 16, 64, 256, 1024}` × repetitions `{1, 10, 100, 1000}`):

1. **Always Normal CUDA**
2. **Always CUDA Graph** (with static buffer input copy)
3. **Adaptive CUDA Selection** (`AdaptiveCUDAExecutor`, 5% improvement threshold + 1σ noise guard)

Key experimental observations:
- **Graph preparation overhead ($C_{\text{graph}}$):** Ranges from **3.46 ms** (batch 64) to **4.28 ms** (batch 16) across all batch sizes.
- **Dynamic input-update overhead ($L_{\text{update}}$):** Adds approximately **0.028–0.031 ms** per inference for batch sizes 1–256, rising to **0.043 ms** per inference at batch size 1024 (due to larger tensor copy volume: `1024 × 512 × 4 bytes ≈ 2 MB` per inference).
- **One-shot inference ($N = 1$):** Normal CUDA wins across all 5 batch sizes. Always CUDA Graph suffers severe slowdowns (e.g., `0.16x` at batch 1: 0.624 ms vs 3.957 ms end-to-end). Adaptive Selection correctly chooses **Normal CUDA** for all $N = 1$ configurations.
- **Small/Medium Batches at High Repetitions ($N \in \{100, 1000\}$):** Adaptive Selection chooses **CUDA Graph** for batch sizes `1, 16, 64, 256`, achieving:
  - Batch 1, $N=1000$: **10.78x** adaptive speedup (`57.032 ms` vs `614.946 ms`)
  - Batch 16, $N=1000$: **8.90x** adaptive speedup (`75.290 ms` vs `669.967 ms`)
  - Batch 64, $N=1000$: **6.03x** adaptive speedup (`116.833 ms` vs `703.987 ms`)
  - Batch 256, $N=1000$: **3.27x** adaptive speedup (`209.617 ms` vs `686.294 ms`)
- **Large Batch (`batch_size = 1024`) Crossover Reversal:**
  In Version 2 (fixed input, no `copy_`), CUDA Graph had a slight edge at $N=100$ (1.01x) and $N=1000$ (1.03x). In Version 3 (with dynamic input updates), the `static_input.copy_` overhead (`0.043 ms/inf`) pushes CUDA Graph's per-inference slope (`0.638 ms/rep`) *above* Normal CUDA's slope (`0.617 ms/rep`), so **Always CUDA Graph is slower than Normal CUDA** at $N=100$ (`68.784 ms` vs `62.405 ms`, `0.91x`) and $N=1000$ (`643.768 ms` vs `618.650 ms`, `0.96x`). Adaptive Selection detects this and selects **Normal CUDA** for all `batch_size = 1024` workloads!

## 2. Model-Based Break-Even Estimates (Version 3, RTX 2050)
| Batch Size | Normal Slope (ms/rep) | Graph+Update Slope (ms/rep) | Input Update Slope (ms/rep) | Graph Prep Median (ms) | Estimated Break-Even $N^*$ |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.6154 | 0.0533 | 0.0282 | 3.8108 | 5.6 |
| 16 | 0.6706 | 0.0703 | 0.0297 | 4.2799 | 5.9 |
| 64 | 0.7052 | 0.1127 | 0.0283 | 3.4625 | 3.3 |
| 256 | 0.6848 | 0.2042 | 0.0309 | 3.9477 | 12.1 |
| 1024 | 0.6174 | 0.6385 | 0.0433 | 4.1941 | No break-even |

*Note: Break-even values are linear-regression estimates from measured wall-clock totals and should not be interpreted as directly measured thresholds.*
