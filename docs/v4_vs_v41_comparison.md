# V4 vs. V4.1 Comparison Report (NVIDIA GeForce RTX 2050)

## 1. Architectural Change: Shared Calibration
- **V4 (`scripts/adaptive_executor_v4.py`):** Executed two separate sequential calibrations (`scenario="first_use"` followed by `scenario="cached"`), exposing them to run-to-run GPU state drift.
- **V4.1 (`scripts/adaptive_executor_v41.py`):** Executes **one shared calibration pass** (`calibrate_shared()`) per `(batch_size, N)` workload (20 total calibration calls vs. 40 in V4), deriving both `first_use` (includes $C_{\text{setup}}$) and `cached` (excludes $C_{\text{setup}}$) cost models and uncertainty margins from the exact same measurements.

## 2. Accuracy & Error Comparison (RTX 2050, 20 Configurations Each)

| Metric | V4 First-Use | V4.1 First-Use | V4 Cached | V4.1 Cached |
|---|---:|---:|---:|---:|
| **Selection Accuracy** | 18/20 (90.0%) | **20/20 (100.0%)** | **18/20 (90.0%)** | 17/20 (85.0%) |
| **Conservative Misses** | 2 | **0** | **2** | 3 |
| **Harmful Misses** | 0 | **0** | 0 | **0** |
| **Mean Abs Speedup Error (%)** | 10.62% | **6.64%** | **6.43%** | 7.89% |
| **Median Abs Speedup Error (%)** | N/A | **3.60%** | N/A | **6.52%** |
| **Best Actual Speedup** | 7.25x (`B=16, N=1000`) | **7.85x** (`B=16, N=1000`) | 7.47x (`B=16, N=1000`) | **8.11x** (`B=16, N=1000`) |

*Honest reporting note:* While V4.1 improved First-Use accuracy from `90.0%` to `100.0%` and cut First-Use MAPE from `10.62%` to `6.64%`, V4.1 Cached accuracy was `85.0%` (vs `90.0%` in V4) due to three conservative misses at `batch_size=1024` (`N=1, 10, 100`) where actual speedups were marginal or within the 5% / $1\sigma$ uncertainty band (`1.01x–1.45x`), with **zero harmful mispredictions**.

## 3. `B=256, N=1000` Repeated Variability Investigation (5 Sessions × 10 Trials)
To determine whether V4's `B=256, N=1000` first-use miss (`0.99x` predicted vs. `3.91x` actual, where GPU monitor recorded `13.79 W` median power) was transient or reproducible, V4.1 ran 5 independent calibration + benchmark sessions with extended `nvidia-smi` telemetry (`clocks.sm`, `clocks.mem`, `power.draw`, `temperature.gpu`, `pstate`):

| Session | Cal First-Use Pred | Trial First-Use Mean ± Std | SM Clock (MHz) | Power Draw Mean (W) | Temp (°C) | P-State |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 3.73x (CUDA Graph) | 3.78x ± 0.20x | 1792.0 | 30.77 W | 56.6 °C | P0 |
| 2 | 3.77x (CUDA Graph) | 3.72x ± 0.24x | 1796.8 | 30.75 W | 55.3 °C | P0 |
| 3 | 3.85x (CUDA Graph) | 3.87x ± 0.22x | 1800.0 | 30.00 W | 54.9 °C | P0 |
| 4 | 4.04x (CUDA Graph) | 3.90x ± 0.32x | 1752.0 (min 1320) | 30.35 W | 54.4 °C | P0 |
| 5 | 3.94x (CUDA Graph) | 4.03x ± 0.25x | 1800.0 | 30.57 W | 54.4 °C | P0 |

**Conclusion:** All 5 sessions (50/50 trials) consistently reproduced `3.72x–4.03x` mean speedup in `P0` at `~30 W` and `1752–1800 MHz`, confirming that the earlier V4 `0.99x` reading was a **transient** system/power anomaly.

## 4. Break-Even Estimates (V4.1 First-Use Median $N^*$)
- `B=1`: **4.36** reps | `B=16`: **5.07** reps | `B=64`: **4.87** reps | `B=256`: **4.47** reps | `B=1024`: **40.09** reps.
*(Note: Break-even estimates are model-based from isolated per-inference medians, not directly measured thresholds.)*
