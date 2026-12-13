# Reducing AI Inference Overhead with CUDA Graphs

A Parallel and GPU Computing project comparing normal PyTorch CUDA inference with CUDA Graph capture and replay on an NVIDIA GeForce RTX 5060 Ti.

## Team Members

| Name | USN |
|---|---|
| Abhijit R H | 01FE25BCI709 |
| Sagar P M | 01FE25BCI712 |
| Chaitra V | 01FE25BCI706 |
| Ishani Goudar | 01FE22BCI009 |

## Project Objective

Investigate whether CUDA Graphs reduce repeated host-side GPU launch overhead during PyTorch model inference. The same MLP workload is executed using normal CUDA and CUDA Graph replay across different batch sizes. We measure GPU-event latency, synchronized wall-clock latency and throughput, validate output consistency, and collect system-level GPU monitoring data.

## Problem Statement

A model inference pass can contain several short GPU operations. During normal eager execution, the host repeatedly dispatches and launches these operations. For small workloads, repeated host-side launch and dispatch overhead can contribute noticeably to end-to-end latency. CUDA Graphs capture a sequence of GPU operations and replay it, reducing repeated host submission work.

## Hardware and Software Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU memory | 16 GB (16,311 MiB reported by `nvidia-smi`) |
| NVIDIA driver | 621.24 |
| CUDA Toolkit compiler | 13.5.37 |
| PyTorch | 2.11.0+cu130 |
| PyTorch CUDA runtime | 13.0 |
| Python | 3.11.9 (64-bit) |
| Operating system | Windows, WDDM driver model |

## Model Architecture

The benchmark uses a feed-forward MLP with three hidden linear layers and ReLU activations.

```text
Input: 512 features
       |
Linear: 512 -> 512
       |
      ReLU
       |
Linear: 512 -> 512
       |
      ReLU
       |
Linear: 512 -> 512
       |
      ReLU
       |
Linear: 512 -> 10
       |
Output: 10 values
```

## Benchmark Methodology

- **Execution methods:** Normal PyTorch CUDA inference and CUDA Graph capture/replay.
- **Batch sizes:** 1, 16, 64, 256 and 1024.
- **Warm-up:** 50 iterations for each execution path and batch size.
- **Timed iterations:** 500 iterations per trial.
- **Trials:** Seven trials per method and batch size.
- **Measurement order:** Normal CUDA and CUDA Graph order alternated between trials.
- **GPU timing:** CUDA events measured elapsed time on the GPU stream.
- **Wall-clock timing:** `time.perf_counter()` around synchronized execution measured elapsed time from the host caller's perspective.
- **Output validation:** `torch.testing.assert_close` used `rtol=1e-4` and `atol=1e-5`; validation passed for all five batch sizes.
- **Statistics:** Median, mean, standard deviation and 95th percentile were calculated from trial measurements.

Throughput is calculated as total inputs processed divided by elapsed seconds. Wall-clock speedup is calculated as median normal CUDA wall-clock latency divided by median CUDA Graph wall-clock latency.

## Benchmark Results

Median wall-clock latency per inference iteration from the completed benchmark:

| Batch size | Normal CUDA (ms) | CUDA Graph (ms) | Speedup | Latency reduction |
|---:|---:|---:|---:|---:|
| 1 | 0.17892 | 0.02595 | 6.90x | 85.50% |
| 16 | 0.17337 | 0.02841 | 6.10x | 83.61% |
| 64 | 0.17357 | 0.03255 | 5.33x | 81.25% |
| 256 | 0.14670 | 0.08504 | 1.73x | 42.03% |
| 1024 | 0.20168 | 0.18003 | 1.12x | 10.74% |

## Performance Graphs

These images are embedded directly from the repository's `graphs/` directory and render on GitHub when the image files are committed at the matching paths.

### 1. Inference latency comparison

![Inference latency comparison](graphs/latency_comparison.png)

### 2. CUDA Graph speedup

![CUDA Graph speedup](graphs/speedup.png)

### 3. Inference throughput comparison

![Inference throughput comparison](graphs/throughput_comparison.png)

### 4. GPU utilization monitoring

![GPU utilization during the monitoring interval](graphs/gpu_utilization.png)

### 5. GPU memory monitoring

![GPU memory usage during the monitoring interval](graphs/gpu_memory.png)

## GPU Monitoring

A separate `nvidia-smi` monitoring process sampled system-level GPU metrics during the monitoring interval.

| Metric | Average | Maximum |
|---|---:|---:|
| GPU utilization | 9.85% | 99% |
| GPU memory used | 1,152.1 MiB | 1,441 MiB |
| GPU temperature | 41.18 °C | 60.36 °C |
| GPU power draw | 19.94 W | 172.33 W |

**Interpretation note:** These readings cover the full monitoring window, including idle periods and possible activity from other processes. They are not isolated measurements for normal CUDA and CUDA Graph phases, so they cannot establish a per-method utilization, power or energy-efficiency advantage.

## Project Structure

```text
CUDA-Graphs-AI-Inference-Optimization/
├── scripts/
│   ├── benchmark.py
│   ├── generate_graphs.py
│   └── analyze_gpu.py
├── results/
│   ├── raw_results.csv
│   ├── summary_results.csv
│   ├── final_performance_table.csv
│   ├── gpu_monitor.csv
│   ├── gpu_analysis_summary.csv
│   └── experiment_config.json
├── graphs/
│   ├── latency_comparison.png
│   ├── speedup.png
│   ├── throughput_comparison.png
│   ├── gpu_utilization.png
│   └── gpu_memory.png
├── screenshots/
│   ├── 01_environment_and_setup/
│   ├── 02_benchmark_execution/
│   └── README.txt
├── report/
│   └── CUDA_Graphs_Final_Project_Report.docx
├── presentation/
│   └── CUDA_Graphs_PGC_Project_Presentation.pptx
├── README.md
├── requirements.txt
└── .gitignore
```

Keep the local `venv/` directory out of GitHub. The structure above is the intended layout; include only files that exist in your final project.

## Screenshots and Experiment Evidence

The images below are embedded using relative Markdown image paths. GitHub displays them directly in the README when the matching PNG files are committed at the exact paths shown.

### Environment and setup screenshots

**01 — GPU detection with `nvidia-smi`**

![NVIDIA RTX 5060 Ti detection, driver and GPU memory](screenshots/01_environment_and_setup/01_gpu_detection_nvidia_smi.png)

**02 — Python and CUDA Toolkit versions**

![Python, pip and CUDA Toolkit versions](screenshots/01_environment_and_setup/02_python_and_cuda_toolkit_versions.png)

**03 — Virtual environment and pip setup**

![Virtual environment creation, activation and pip update](screenshots/01_environment_and_setup/03_virtual_environment_and_pip_setup.png)

**04 — PyTorch CUDA installation**

![PyTorch and torchvision CUDA wheel installation](screenshots/01_environment_and_setup/04_pytorch_cuda_installation.png)

**05 — PyTorch CUDA and GPU verification**

![PyTorch CUDA availability and GPU verification](screenshots/01_environment_and_setup/05_pytorch_cuda_gpu_verification.png)

### Benchmark execution screenshots

**06 — Benchmark model and startup**

![Benchmark startup, GPU details and MLP architecture](screenshots/02_benchmark_execution/06_benchmark_model_and_start.png)

**07 — Batch size 1 results**

![Batch size 1 benchmark and output validation](screenshots/02_benchmark_execution/07_batch_size_1_results.png)

**08 — Batch size 16 results**

![Batch size 16 benchmark and output validation](screenshots/02_benchmark_execution/08_batch_size_16_results.png)

**09 — Batch size 64 results**

![Batch size 64 benchmark and output validation](screenshots/02_benchmark_execution/09_batch_size_64_results.png)

**10 — Batch size 256 results**

![Batch size 256 benchmark and output validation](screenshots/02_benchmark_execution/10_batch_size_256_results.png)

**11 — Batch size 1024 and raw results saved**

![Batch size 1024 benchmark and raw CSV save confirmation](screenshots/02_benchmark_execution/11_batch_size_1024_and_raw_results_saved.png)

> Add any separately captured final summary, GPU monitoring and graph screenshots using the same `![description](relative/path.png)` syntax. An image reference only renders if the image file is committed at that exact path.

## Commands and One-Line Explanations

Run commands from the project root in Windows Command Prompt.

| Command | One-line explanation |
|---|---|
| `python --version` | Displays the installed Python version. |
| `pip --version` | Displays the pip version and its Python installation path. |
| `nvidia-smi` | Displays NVIDIA GPU, driver, memory, utilization and process information. |
| `nvcc --version` | Displays the installed CUDA Toolkit compiler version. |
| `python -m venv venv` | Creates an isolated Python virtual environment named `venv`. |
| `venv\Scripts\activate` | Activates the project's virtual environment in Windows Command Prompt. |
| `python -m pip install --upgrade pip` | Updates pip inside the active environment. |
| `python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130` | Installs the selected PyTorch and torchvision CUDA 13.0 wheels. |
| `python -m pip install matplotlib pandas numpy` | Installs libraries used for plotting, CSV handling and numerical analysis. |
| `python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"` | Verifies PyTorch, CUDA runtime, CUDA availability and detected GPU. |
| `python scripts\benchmark.py` | Runs normal CUDA and CUDA Graph inference benchmarks for all configured batch sizes. |
| `python scripts\generate_graphs.py` | Reads the benchmark summary CSV and generates latency, speedup and throughput graphs. |
| `nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv -lms 500 -f results\gpu_monitor.csv` | Samples system-level GPU metrics every 500 ms and writes them to a CSV file. |
| `python scripts\analyze_gpu.py` | Analyzes the saved GPU monitoring CSV and generates utilization and memory graphs. |
| `type results\summary_results.csv` | Prints the aggregate benchmark summary in the terminal. |
| `type results\gpu_analysis_summary.csv` | Prints the GPU monitoring summary in the terminal. |
| `dir results` | Lists the generated result files. |
| `git status` | Shows changed, untracked and staged files in the local Git repository. |
| `git add .` | Stages project files for the next Git commit, subject to `.gitignore`. |
| `git commit -m "Add CUDA Graph benchmark results and documentation"` | Creates a commit containing the staged project changes. |
| `git push -u origin main` | Pushes the local `main` branch to the GitHub remote and sets its upstream. |

### GPU monitoring procedure

1. Open a second Command Prompt window and navigate to the project root.
2. Start the `nvidia-smi` monitoring command shown above.
3. Run `python scripts\benchmark.py` in the first terminal.
4. After the benchmark completes, return to the monitoring terminal and press `Ctrl+C` to stop sampling.
5. Run `python scripts\analyze_gpu.py` to summarize the saved monitoring data.

## Conclusion

The experiment compared normal PyTorch CUDA inference with CUDA Graph capture and replay for an MLP on an NVIDIA GeForce RTX 5060 Ti. Numerical output validation passed for all five batch sizes. In the reported run, CUDA Graph replay reduced median wall-clock latency at every tested batch size. The largest measured speedup was 6.90x at batch size 1, while the speedup was 1.12x at batch size 1024. The measured benefit decreased as batch size increased, consistent with host-side launch overhead representing a larger fraction of execution time for smaller workloads. CUDA Graphs reduce repeated host-side launch work; they do not make the underlying GPU kernels intrinsically faster.

## Future Scope

1. **More model architectures:** Evaluate CNNs, transformer blocks and other inference workloads.
2. **Controlled profiling:** Use a GPU profiler to separate host launch overhead from GPU kernel execution time.
3. **Isolated GPU monitoring:** Measure normal CUDA and CUDA Graph phases in separate controlled windows.
4. **Repeated independent runs:** Repeat the experiment across multiple sessions to assess run-to-run variation.
5. **Tail latency:** Measure P90, P95 and P99 latency under realistic inference conditions.
6. **Energy analysis:** Measure energy per inference under controlled power-monitoring conditions.
7. **More batch sizes and input shapes:** Explore a wider range of workload configurations.

## Reproducibility Notes

- Use the same PyTorch version, CUDA-enabled environment, model, input shape and benchmark settings to reproduce the reported run.
- Do not upload `venv/`; recreate it using the setup commands.
- Results are specific to this MLP, GPU, software stack and benchmark procedure.
- GPU monitoring values are system-level samples, not isolated comparisons between execution methods.
- Measurements may vary with system load, GPU clocks, background processes and thermal conditions.
