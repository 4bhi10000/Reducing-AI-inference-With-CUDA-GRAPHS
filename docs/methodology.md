# Experimental Methodology: Adaptive CUDA Execution Selection

## 1. Research Objective
This study evaluates when CUDA Graph capture and replay reduces end-to-end PyTorch inference latency compared to standard eager CUDA execution, and validates a workload-aware adaptive selector (`AdaptiveCUDAExecutor`) that chooses the lower-cost path dynamically.

## 2. Latency Decomposition
To avoid conflating distinct hardware and software costs, the benchmark separates five timing components:

1. **Graph Preparation Overhead ($C_{\text{graph}}$):**
   Host-observed wall-clock duration required to allocate persistent static input buffers, instantiate `torch.cuda.CUDAGraph`, capture the forward pass under `torch.cuda.graph`, execute one initial verification replay, and synchronize the CUDA stream.
2. **GPU Execution Time (CUDA-Event Interval):**
   Device-side elapsed time recorded using `torch.cuda.Event(enable_timing=True)` around the execution kernel stream. This isolates GPU compute and memory-copy execution from Python-level host dispatch overhead.
3. **Host Dispatch Overhead:**
   CPU-side Python, PyTorch dispatcher, and CUDA driver launch latency incurred per kernel invocation. In small-batch workloads (`batch_size` = 1 or 16), host dispatch dominates GPU compute time during eager execution; CUDA Graphs amortize this by submitting the captured graph in a single launch.
4. **Input-Update Overhead ($L_{\text{update}}$):**
   Real-world inference processes varying inputs rather than a single static tensor. Because CUDA Graphs bind to fixed virtual memory addresses, new GPU-resident inputs are copied into the graph's persistent static input buffer (`static_input.copy_(new_input)`) prior to `graph.replay()`. We measure $L_{\text{update}}$ independently so it is explicitly accounted for in the per-inference graph cost.
5. **End-to-End Inference Latency:**
   Total host-observed wall-clock time from the caller's perspective, measured with `time.perf_counter()` bracketed by `torch.cuda.synchronize()`:
   - **Normal CUDA:** $T_{\text{normal}}(N) = N \times L_{\text{normal}}$
   - **CUDA Graph (with dynamic updates):** $T_{\text{graph}}(N) = C_{\text{graph}} + N \times (L_{\text{graph}} + L_{\text{update}})$

## 3. Adaptive Cost Model & Decision Rule
The theoretical break-even repetition count $N^*$ is estimated as:
$$N^* = \frac{C_{\text{graph}}}{L_{\text{normal}} - L_{\text{graph}} - L_{\text{update}}}$$
$N^*$ is only defined when $L_{\text{normal}} > L_{\text{graph}} + L_{\text{update}}$ (i.e., when per-inference graph replay plus input-update cost is strictly lower than eager execution). Because $N^*$ is derived from linear regression / per-iteration medians, it is reported as a **model-based estimate** rather than a directly measured threshold.

To prevent selecting CUDA Graphs on negligible or noisy differences, `AdaptiveCUDAExecutor` selects **CUDA Graph** only when all of the following hold:
1. Graph capture succeeds and numerical equivalence passes (`torch.testing.assert_close` with `rtol=1e-4`, `atol=1e-5`).
2. $T_{\text{graph}}(N) < T_{\text{normal}}(N)$.
3. Relative latency reduction meets or exceeds the configurable minimum improvement threshold (default: **5.0%**).
4. Absolute time saved exceeds the combined measurement noise margin ($\sigma_{\text{combined}} = \sqrt{\sigma_{\text{normal}}^2 + \sigma_{\text{graph}}^2}$).

Otherwise, the selector defaults to **Normal CUDA** (and falls back safely to Normal CUDA if graph capture raises an exception).

## 4. Experimental Protocol (Version 3)
- **Model:** `InferenceMLP` (`512 -> 512 -> 512 -> 512 -> 10` with ReLU activations) in `eval()` and `torch.inference_mode()`.
- **Workload Grid:** Batch sizes `{1, 16, 64, 256, 1024}` × Expected repetitions `{1, 10, 100, 1000}` (20 configurations).
- **Warmup:** 50 iterations per batch size before measurement.
- **Trials:** 15 independent setup trials for $C_{\text{graph}}$ and 15 timed trials per configuration across three strategies (`Always Normal CUDA`, `Always CUDA Graph`, `Adaptive CUDA Selection`), with strategy execution order rotated across trials (`(trial - 1) % 3`) to mitigate ordering and thermal drift bias.
- **Statistics:** Median (primary robust estimator), mean, sample standard deviation (`ddof=1`), 95th percentile (P95), minimum, maximum, and 95% $t$-confidence intervals.
- **Hardware Isolation:** Results from the NVIDIA GeForce RTX 2050 (4 GB VRAM) and any future validation runs on the NVIDIA GeForce RTX 5060 Ti (16 GB VRAM) are stored and analyzed separately.
