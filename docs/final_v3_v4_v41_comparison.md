# Final Research Freeze Comparison: V3 vs. V4 vs. V4.1 (RTX 2050)

*All measurements below were collected on NVIDIA GeForce RTX 2050 (4 GB VRAM), PyTorch 2.14.1+cu130, CUDA 13.0, Python 3.14.7 (Windows). Version 1 RTX 5060 Ti results are kept strictly separate.*

## 1. Cross-Version Summary

| Metric | V3 (Baseline, First-Use) | V4 (First-Use) | V4 (Cached) | V4.1 (First-Use) | V4.1 (Cached) |
|---|---:|---:|---:|---:|---:|
| **Calibration Architecture** | Per-profile (First-Use only) | Sequential (2 calls/workload) | Sequential (2 calls/workload) | **Shared (1 call/workload)** | **Shared (1 call/workload)** |
| **Output Handling** | Asymmetric (Graph only) | Symmetric `.clone()` | Symmetric `.clone()` | Symmetric `.clone()` | Symmetric `.clone()` |
| **Configurations Tested** | 20 | 20 | 20 | 20 | 20 |
| **Selection Accuracy** | 16/20 (80.0%) | 18/20 (90.0%) | 18/20 (90.0%) | **20/20 (100.0%)** | 17/20 (85.0%) |
| **Conservative Misses** | 4 | 2 | 2 | **0** | 3 (`B=1024`) |
| **Harmful Mispredictions** | 0 | 0 | 0 | **0** | **0** |
| **Mean Abs Speedup Error** | N/A | 10.62% | 6.43% | **6.64%** | 7.89% |
| **Median Abs Speedup Error** | N/A | N/A | N/A | **3.60%** | 6.52% |
| **Best Actual Speedup** | 9.34x (`B=1, N=1000`) | 7.25x (`B=16, N=1000`) | 7.47x (`B=16, N=1000`) | **7.85x** (`B=16, N=1000`) | **8.11x** (`B=16, N=1000`) |

## 2. Key Conclusions
1. **V4.1 is the recommended final project version** because it eliminates sequential calibration drift, cuts calibration overhead in half (20 calls instead of 40), achieves **20/20 (100%)** first-use accuracy, maintains **0 harmful mispredictions** across both scenarios, and adds extended `nvidia-smi` telemetry (`clocks.sm`, `clocks.mem`, `pstate`).
2. **Cached Conservative Misses (`B=1024, N=1, 10, 100`):** All three misses in V4.1 cached mode occur at `batch_size=1024` where actual speedup is marginal (`1.01x–1.45x`) and dynamic input-copy overhead (`~0.04–0.05 ms/inf`) nearly equals host launch savings; the scheduler's 5% threshold and $1\sigma$ noise guard conservatively default to `Normal CUDA`.
3. **Preserved Baselines:** All V1, V2, V3, V4, and V4.1 source files, raw trial CSVs, summary CSVs, and graphs remain intact and unmodified.
