# Confidence-Aware, Hardware-Specific Adaptive CUDA Execution

### An Intelligent Framework for Selecting Between Normal CUDA Execution and CUDA Graph Replay for AI Inference

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.14-blue?logo=python](https://img.shields.io/badge/Python-3.14-blue?logo=python)" alt="Python"/>   \<img src="[https://img.shields.io/badge/PyTorch-2.14.1-EE4C2C?logo=pytorch](https://img.shields.io/badge/PyTorch-2.14.1-EE4C2C?logo=pytorch)" alt="PyTorch"/>   \<img src="[https://img.shields.io/badge/CUDA-13.0-76B900?logo=nvidia](https://img.shields.io/badge/CUDA-13.0-76B900?logo=nvidia)" alt="CUDA"/>   \<img src="[https://img.shields.io/badge/Platform-Windows-0078D4?logo=windows](https://img.shields.io/badge/Platform-Windows-0078D4?logo=windows)" alt="Windows"/>   \<img src="[https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit)" alt="Streamlit"/> \</p>

---

## 1. Project Overview

AI inference involves executing trained machine learning and deep learning models to generate predictions. When these models run on NVIDIA GPUs, execution overhead can become a significant part of the total inference time.

Traditional PyTorch CUDA execution launches GPU operations individually. Every operation may involve CPU-side launch overhead, which becomes particularly noticeable when a model contains many small operations.

**CUDA Graphs** provide a way to reduce this overhead by capturing a sequence of GPU operations and replaying them as a single graph.

However, CUDA Graphs are not always faster.

Graph capture introduces an initial setup cost, and the benefit of replay depends on several factors:

- Model architecture.
- Batch size.
- Number of expected repetitions.
- GPU hardware.
- Kernel execution time.
- Graph capture overhead.
- Software and hardware compatibility.

Our project develops a **confidence-aware, hardware-specific adaptive execution framework** that decides whether to use Normal CUDA execution or CUDA Graph replay.

Instead of blindly selecting CUDA Graphs, the framework estimates the total execution cost of both methods, considers prediction uncertainty, and selects CUDA Graphs only when the predicted benefit is sufficiently reliable.

The project also includes an interactive research and inference dashboard for live GPU execution, model testing, performance analysis and historical research visualization.

## 2. Problem Statement

CUDA Graphs can improve inference performance by reducing CPU launch overhead. However, their benefits vary across workloads and hardware configurations.

A strategy that performs well on one GPU may not perform equally well on another GPU.

Similarly, a configuration that benefits from CUDA Graph replay at a small batch size may not benefit at a larger batch size or when the number of repetitions is low.

A fixed execution strategy cannot reliably handle all these conditions.

The main problem addressed by this project is:

**How can an AI inference system automatically select the most suitable GPU execution strategy while considering hardware differences, workload characteristics, graph capture overhead and prediction uncertainty?**

## 3. Project Objectives

1. Compare Normal CUDA execution with CUDA Graph replay.
2. Study the impact of batch size and repetition count on execution performance.
3. Support multiple neural network architectures.
4. Develop a hardware-specific workload performance prediction mechanism.
5. Estimate uncertainty in predicted execution costs.
6. Introduce confidence-aware adaptive execution.
7. Prefer safe Normal CUDA execution when the predicted Graph benefit is uncertain.
8. Evaluate the framework on different NVIDIA GPUs.
9. Develop a dashboard for live execution and research analytics.
10. Preserve reproducible experimental evidence and independently evaluate held-out configurations.

## 4. Understanding CUDA Graphs

### 4.1 Normal CUDA Execution

In normal PyTorch CUDA execution, operations are launched individually.

For example, a neural network may perform:

1. Matrix multiplication.
2. Activation function.
3. Another matrix multiplication.
4. Normalization.
5. Output calculation.

Each operation may require CPU-side launch activity before the GPU executes it.

For workloads containing many small operations, this launch overhead can become significant.

### 4.2 CUDA Graph Execution

CUDA Graphs allow a sequence of GPU operations to be captured and replayed.

The process is:

1. Perform warmup operations.
2. Capture the GPU operations into a CUDA Graph.
3. Complete the capture process.
4. Replay the captured graph for subsequent executions.

Instead of repeatedly launching individual operations from the CPU, the system replays the captured sequence.

\<image-placeholder />

### 4.3 Normal CUDA vs CUDA Graph

| Feature             | Normal CUDA           | CUDA Graph                                |
| ------------------- | --------------------- | ----------------------------------------- |
| Operation launching | Individual launches   | Captured graph replay                     |
| Initial setup       | Normal initialization | Graph capture required                    |
| CPU launch overhead | Generally higher      | Generally lower                           |
| Capture overhead    | Not applicable        | Present                                   |
| Input shapes        | Flexible              | Usually requires compatible static shapes |
| Best use case       | Flexible workloads    | Repeated compatible workloads             |

**Important:** CUDA Graphs do not guarantee faster execution. Their benefit depends on whether the replay savings compensate for capture and setup costs.

## 5. Proposed System

Our solution uses a hardware-specific adaptive execution architecture.

The system follows these steps:

1. Identify the GPU and software environment.
2. Identify the workload architecture and configuration.
3. Retrieve the corresponding hardware-specific performance profile.
4. Predict Normal CUDA and CUDA Graph execution costs.
5. Estimate uncertainty around the predictions.
6. Calculate confidence.
7. Apply conservative decision conditions.
8. Select CUDA Graph or Normal CUDA.
9. Execute the workload.
10. Record execution metrics and explain the decision.

### 5.1 System Architecture

```mermaid
flowchart TD
    A["User Workload"] --> B["Hardware Detection"]
    B --> C["Workload Profiling"]
    C --> D["Hardware-Specific Profile"]
    D --> E["Latency Prediction"]
    E --> F["Uncertainty Estimation"]
    F --> G["Confidence Estimation"]
    G --> H{"Confidence HIGH?"}
    H -->|Yes| I{"Conservative Cost Test"}
    H -->|No| J["Normal CUDA"]
    I -->|Graph is Safely Cheaper| K["CUDA Graph"]
    I -->|Otherwise| J
    K --> L["Execution and Validation"]
    J --> L
    L --> M["Metrics and Decision Explanation"]
    M --> N["Dashboard and Research Analytics"]
```

### 5.2 Main Components

| Component             | Responsibility                               |
| --------------------- | -------------------------------------------- |
| Hardware Matcher      | Identifies and checks GPU compatibility      |
| Workload Profiler     | Collects workload characteristics            |
| Latency Predictor     | Predicts execution latency                   |
| Calibration Manager   | Loads and manages calibration profiles       |
| Uncertainty Estimator | Calculates conservative prediction intervals |
| Confidence Estimator  | Assigns HIGH, MEDIUM or LOW confidence       |
| Decision Engine       | Selects Normal CUDA or CUDA Graph            |
| Adaptive Executor     | Executes the selected strategy               |
| Dashboard             | Displays live results and research analytics |

## 6. Mathematical Foundation

The framework compares the total estimated cost of Normal CUDA and CUDA Graph execution.

### 6.1 Important Variables

| Symbol     | Meaning                                     |
| ---------- | ------------------------------------------- |
| (B)        | Batch size                                  |
| (N)        | Expected number of repetitions              |
| (\hat L_n) | Predicted Normal CUDA latency per execution |
| (\hat L_g) | Predicted CUDA Graph replay latency         |
| (\hat C_g) | Predicted graph capture/setup cost          |
| (\hat T_n) | Estimated total Normal CUDA cost            |
| (\hat T_g) | Estimated total Graph cost                  |
| (\Delta)   | Predicted cost difference                   |

### 6.2 Normal CUDA Total Cost

Normal CUDA executes the workload repeatedly.

[
\boxed{\hat T_n=N\hat L_n}
]

### 6.3 CUDA Graph Total Cost

CUDA Graph execution includes initial capture/setup cost and repeated graph replay.

[
\boxed{\hat T_g=\hat C_g+N\hat L_g}
]

### 6.4 Predicted Benefit

The difference between the two predicted costs is:

[
\boxed{\Delta=\hat T_n-\hat T_g}
]

Interpretation:

- If (\Delta>0), CUDA Graph is predicted to be faster.
- If (\Delta<0), Normal CUDA is predicted to be faster.
- If (\Delta) is close to zero, the predicted advantage may not justify switching.

### 6.5 Why Repetition Count Matters

Consider this illustrative example:

| Parameter            | Value |
| -------------------- | ----: |
| Normal CUDA latency  | 10 ms |
| Graph replay latency |  4 ms |
| Graph capture cost   | 30 ms |

For (N=1):

[
T_n=1\times10=10\text{ ms}
]

[
T_g=30+(1\times4)=34\text{ ms}
]

Normal CUDA is faster.

For (N=100):

[
T_n=100\times10=1000\text{ ms}
]

[
T_g=30+(100\times4)=430\text{ ms}
]

CUDA Graph is faster.

This demonstrates why a fixed execution strategy is insufficient.

## 7. Confidence-Aware Decision Making

A simple latency prediction is not enough. Predictions may be inaccurate because of measurement variation, hardware differences and unseen workload configurations.

Our framework uses prediction intervals and conservative cost bounds.

### 7.1 Prediction Intervals

Instead of predicting only one latency value, the framework estimates a range.

For example:

Normal CUDA:

[
T_n\in[T_n^-,T_n^+]
]

CUDA Graph:

[
T_g\in[T_g^-,T_g^+]
]

The framework uses conservative bounds:

[
T_n^-=N L_n^-
]

[
T_g^+=C_g^++N L_g^+
]

### 7.2 Safety Margin

A 5% safety margin is applied:

[
M=0.05T_n^-
]

### 7.3 Conservative Graph Selection Rule

CUDA Graph is selected only when:

[
\boxed{T_g^+ + M < T_n^-}
]

Additionally, confidence must be HIGH and all compatibility and calibration requirements must be satisfied.

If these conditions are not met, the framework selects Normal CUDA.

### 7.4 Confidence Levels

| Confidence | Meaning                                                                       | Action                                             |
| ---------- | ----------------------------------------------------------------------------- | -------------------------------------------------- |
| HIGH       | Sufficient compatible native evidence and reliable bounds                     | Graph may be selected if the cost condition passes |
| MEDIUM     | Predicted benefit exists, but evidence is incomplete or uncertain             | Normal CUDA                                        |
| LOW        | Missing profile, unsupported workload, extrapolation or insufficient evidence | Normal CUDA                                        |

Transferred hardware profiles are restricted and cannot qualify for HIGH confidence.

### 7.5 Residual-Based Uncertainty Estimation

The framework uses multiplicative log-space residuals:

[
r=\ln\left(\frac{y}{\hat y}\right)
]

Where:

- (y) is the observed measurement.
- (\hat y) is the predicted measurement.

A split-conformal quantile is calculated from independent calibration residuals.

For a 90% marginal interval:

[
k=\lceil(n+1)\times0.90\rceil
]

The corresponding absolute residual quantile is:

[
q=|r|\_{(k)}
]

The multiplicative factor is:

[
F=e^q
]

The prediction interval becomes:

[
\boxed{\left[\frac{\hat y}{F},\hat yF\right]}
]

The implementation requires at least 30 independent residual observations per component.

**Research limitation:** Marginal 90% intervals do not automatically guarantee 90% joint coverage across multiple components. Empirical coverage must be evaluated on held-out data.

## 8. Experimental Methodology

The project supports three workload families:

### 8.1 MLP

Multi-Layer Perceptron models use fully connected layers.

They are useful for studying workloads dominated by matrix multiplication and activation operations.

### 8.2 CNN

Convolutional Neural Networks process spatial features through convolution operations.

They help evaluate workloads with different GPU kernel characteristics.

### 8.3 Transformer

Transformer workloads use attention and feed-forward operations.

They help evaluate execution behavior in models with more complex computational patterns.

### 8.4 Experimental Data Separation

The framework uses three separate datasets:

| Dataset | Purpose                                               |
| ------- | ----------------------------------------------------- |
| D_fit   | Fit the latency prediction model                      |
| D_res   | Estimate prediction uncertainty                       |
| D_eval  | Evaluate final performance on held-out configurations |

This separation helps prevent evaluation leakage.

The final held-out evaluation contains 36 configurations and 252 raw trials per GPU.

### 8.5 Workload Configuration

The experimental configurations vary:

- Model architecture.
- Batch size.
- Expected repetitions.
- GPU hardware.

The evaluation includes both known configurations and configurations not directly represented by the fitting anchors.

## 9. Hardware Configuration

The framework was evaluated on two NVIDIA GPUs.

### RTX 2050

| Specification      | Value                   |
| ------------------ | ----------------------- |
| GPU                | NVIDIA GeForce RTX 2050 |
| VRAM               | 4 GB                    |
| Compute Capability | 8.6                     |
| Driver             | 581.29                  |
| CUDA Runtime       | 13.0                    |
| PyTorch            | 2.14.1+cu130            |
| Python             | 3.14.7                  |

### RTX 5060 Ti

| Specification      | Value                      |
| ------------------ | -------------------------- |
| GPU                | NVIDIA GeForce RTX 5060 Ti |
| VRAM               | 16 GB                      |
| Compute Capability | 12.0                       |
| Driver             | 610.88                     |
| CUDA Runtime       | 13.0                       |
| PyTorch            | 2.14.1+cu130               |
| Python             | 3.12.10                    |

The two GPUs have different hardware characteristics. Therefore, each GPU uses its own native calibration profile.

## 10. Evaluation Results

The following results come from the frozen held-out evaluation.

### 10.1 Overall Comparison

| Metric                        | RTX 2050 | RTX 5060 Ti |
| ----------------------------- | -------: | ----------: |
| Evaluated configurations      |       36 |          36 |
| Raw evaluation trials         |      252 |         252 |
| Decision accuracy             |   72.22% |      66.67% |
| Correct decisions             |       26 |          24 |
| Harmful Graph selections      |        0 |           0 |
| Conservative Normal decisions |       10 |          12 |
| Graph selection rate          |   25.00% |      27.78% |
| Actual Graph win rate         |   52.78% |      61.11% |
| Mean normalized regret        |   26.04% |      23.62% |
| Median normalized regret      |    0.00% |       0.00% |

### 10.2 Understanding Decision Accuracy

Decision accuracy measures how often the selected execution strategy matches the strategy that actually has the lower measured total cost.

[
Accuracy=\frac{\text{Correct Decisions}}{\text{Total Configurations}}\times100
]

RTX 2050:

[
\frac{26}{36}\times100=72.22%
]

RTX 5060 Ti:

[
\frac{24}{36}\times100=66.67%
]

A higher accuracy does not necessarily mean lower overall regret because the cost of individual incorrect decisions can vary significantly.

### 10.3 Harmful and Conservative Decisions

**Harmful Graph selection:** CUDA Graph is selected, but Normal CUDA is actually faster.

**Conservative Normal selection:** Normal CUDA is selected, even though CUDA Graph would have been faster.

| GPU         | Harmful Graph | Conservative Normal |
| ----------- | ------------: | ------------------: |
| RTX 2050    |             0 |                  10 |
| RTX 5060 Ti |             0 |                  12 |

The framework avoided harmful Graph selections in both held-out evaluations, but it also missed some opportunities to use faster Graph execution.

This is an important safety-performance trade-off.

### 10.4 Regret

Regret measures the extra execution cost caused by selecting a strategy that was not the fastest.

For configuration (i):

[
Regret_i=T\_{\text{selected},i}-T\_{\text{best},i}
]

Total regret:

[
\boxed{Regret\_{\text{total}}=\sum_i Regret_i}
]

The normalized regret for a configuration is:

[
NormalizedRegret_i=
\frac{T\_{\text{selected},i}-T\_{\text{best},i}}
{T\_{\text{best},i}}\times100
]

| Metric                 |     RTX 2050 | RTX 5060 Ti |
| ---------------------- | -----------: | ----------: |
| Total regret           | 1309.8393 ms | 217.3509 ms |
| Mean regret            |   36.3844 ms |   6.0375 ms |
| Maximum regret         |  638.8130 ms |  59.4553 ms |
| Mean normalized regret |       26.04% |      23.62% |

**Important:** Absolute regret in milliseconds should not be compared directly across GPUs as a measure of overall model quality. Hardware latency scales differ, and the RTX 2050 result includes a large individual outlier.

The largest RTX 2050 regret occurred in the CNN baseline at batch size 32 and repetition count 1000.

### 10.5 Confidence Interval Coverage

Coverage measures how often the actual measured value falls inside the predicted uncertainty interval.

| GPU         | Coverage metric | HIGH-confidence coverage |
| ----------- | --------------- | -----------------------: |
| RTX 2050    | Normal CUDA     |                   41.67% |
| RTX 2050    | Graph E2E       |                   95.83% |
| RTX 2050    | Joint           |                   41.67% |
| RTX 5060 Ti | Normal CUDA     |                   79.17% |
| RTX 5060 Ti | Graph E2E       |                  100.00% |
| RTX 5060 Ti | Joint           |                   79.17% |

These results show that prediction uncertainty remains an important limitation.

The observed Normal CUDA coverage is below the intended 90% marginal target on both GPUs. The RTX 2050 results show particularly poor Normal CUDA coverage.

Therefore, the confidence intervals should not be described as achieving their intended coverage guarantee.

### 10.6 Graph Selection vs Actual Graph Win Rate

The framework selected CUDA Graph less frequently than the number of configurations where Graph was actually faster.

| GPU         | Graph selected | Graph actually faster |
| ----------- | -------------: | --------------------: |
| RTX 2050    |         25.00% |                52.78% |
| RTX 5060 Ti |         27.78% |                61.11% |

This illustrates the conservative behavior of the decision engine.

It prioritizes avoiding harmful Graph selections over maximizing Graph usage.

## 11. Research Graphs and Visualizations

The repository contains generated charts for the individual GPU evaluations and cross-GPU comparison.

### 11.1 Cross-GPU Decision Accuracy



This graph compares the percentage of correct adaptive execution decisions on both GPUs.

### 11.2 Harmful vs Conservative Decisions



This graph highlights the safety-performance trade-off.

A harmful Graph decision can increase execution time, while a conservative Normal decision can miss a possible performance improvement.

### 11.3 Normalized Regret Comparison



Normalized regret expresses the additional cost relative to the fastest measured execution strategy.

This makes comparison more meaningful across hardware with different latency scales.

### 11.4 Confidence Distribution



This graph shows how the framework distributes configurations across confidence levels.

### 11.5 High-Confidence Interval Coverage



This graph evaluates whether measured execution costs fall within the predicted uncertainty intervals.

### 11.6 Workload-Normalized Regret



This visualization compares regret across the different workload families.

### 11.7 Graph Selection vs Actual Win Rate



This graph compares how frequently the framework selected Graph execution against how frequently Graph execution was actually faster.

### 11.8 Individual GPU Analysis

Additional analysis charts are available in:

- `graphs/v5/rtx2050/`
- `graphs/v5/rtx5060ti/`

These contain the individual GPU evaluation visualizations.

## 12. Performance Metrics Explained

This section summarizes the main metrics used in the project.

| Metric                        | What it measures                                                     | Why it matters                              |
| ----------------------------- | -------------------------------------------------------------------- | ------------------------------------------- |
| Latency                       | Time required to execute a workload                                  | Measures execution speed                    |
| Throughput                    | Number of workloads processed per unit time                          | Measures processing capacity                |
| Speedup                       | Relative improvement of one execution method over another            | Quantifies performance improvement          |
| Graph Capture Cost            | Time required to capture and prepare a CUDA Graph                    | Measures initial Graph overhead             |
| Graph Replay Latency          | Time required for one Graph replay                                   | Measures repeated execution cost            |
| Graph E2E Latency             | Capture cost plus replay execution cost                              | Measures total Graph cost                   |
| Decision Accuracy             | Percentage of correct strategy selections                            | Evaluates the adaptive decision engine      |
| Harmful Graph Selection       | Graph selected when Normal CUDA is faster                            | Measures risky decisions                    |
| Conservative Normal Selection | Normal CUDA selected when Graph is faster                            | Measures missed optimization opportunities  |
| Regret                        | Additional cost compared with the fastest measured strategy          | Measures decision inefficiency              |
| Normalized Regret             | Regret expressed as a percentage of the best measured cost           | Enables relative comparison                 |
| Prediction Interval Coverage  | Percentage of observations inside predicted bounds                   | Evaluates uncertainty estimation            |
| Confidence Level              | Reliability category assigned to a decision                          | Controls whether Graph selection is allowed |
| GPU Utilization               | Percentage of GPU processing activity                                | Helps understand GPU workload activity      |
| VRAM Usage                    | GPU memory occupied during execution                                 | Helps identify memory requirements          |
| Temperature                   | GPU operating temperature                                            | Helps monitor thermal conditions            |
| Power Consumption             | Electrical power consumed by the GPU                                 | Helps characterize energy behavior          |
| Output Equivalence            | Whether the two execution paths produce sufficiently similar outputs | Ensures execution correctness               |

### 12.1 Latency

Latency is the time required to complete an inference or workload execution.

Lower latency generally means faster individual execution.

### 12.2 Throughput

Throughput measures the number of executions completed per second.

[
Throughput=\frac{\text{Number of Executions}}{\text{Total Time}}
]

Higher throughput means more work can be processed in a given time.

### 12.3 Speedup

Speedup compares Normal CUDA execution time with CUDA Graph execution time.

[
Speedup=\frac{T\_{\text{Normal}}}{T\_{\text{Graph}}}
]

Example:

If Normal CUDA takes 100 ms and Graph E2E takes 25 ms:

[
Speedup=\frac{100}{25}=4\times
]

This means the Graph execution is four times faster for that measured comparison.

### 12.4 Graph Capture Cost

Graph capture cost is the initial time required to prepare the graph.

It is important because a Graph may be slower for a small number of repetitions even when its replay latency is lower.

### 12.5 Graph End-to-End Cost

[
T_g=C_g+NL_g
]

This includes the initial capture/setup cost and repeated graph execution.

It provides a more complete comparison than replay latency alone.

### 12.6 GPU Utilization

GPU utilization indicates how actively the GPU is processing workloads.

High utilization does not automatically mean better performance. It must be interpreted alongside latency and throughput.

### 12.7 VRAM Usage

VRAM is the memory available on the GPU.

The framework monitors memory usage to understand resource requirements and avoid configurations that exceed available GPU memory.

### 12.8 Output Equivalence

Output equivalence checks whether Normal CUDA and CUDA Graph execution produce sufficiently similar results.

The implementation uses numerical tolerances:

[
|Output_n-Output_g|\leq atol+rtol|Output_n|
]

This helps ensure that performance improvements do not come at the cost of incorrect outputs.

## 13. Interactive Dashboard

The project includes a Streamlit-based dashboard that combines live GPU execution with historical research analytics.

### Dashboard Pages

| Page                       | Description                                                        |
| -------------------------- | ------------------------------------------------------------------ |
| Overview                   | Project summary and GPU information                                |
| Live Adaptive Execution    | Run workloads and inspect adaptive decisions                       |
| Adaptive Decision Engine   | Understand confidence levels and decision logic                    |
| GPU Monitor                | Monitor GPU utilization, memory, temperature and power             |
| Research Analytics         | Explore frozen held-out evaluation results                         |
| GPU Performance Comparison | Compare RTX 2050 and RTX 5060 Ti                                   |
| Model Inference Lab        | Run pretrained image classification and synthetic tensor workloads |

### 13.1 Model Inference Lab

The Model Inference Lab supports:

**Pretrained Image Classification**

- Image upload.
- MobileNetV3-Small.
- ResNet-18.
- Top-1 prediction.
- Top-5 predictions.
- Confidence scores.
- Normal CUDA and CUDA Graph comparison.

**Synthetic Tensor Workload Testing**

- MLP.
- CNN.
- Transformer.
- Batch size configuration.
- Repetition configuration.
- Adaptive execution.
- Performance comparison.

Image-classification benchmarking is labeled experimental and uncalibrated. It does not reuse unrelated synthetic-workload calibration profiles.

### 13.2 Dashboard Theme

The dashboard supports:

- Light Mode.
- Dark Mode.
- Responsive layouts.
- Interactive Plotly charts.
- Experiment history.

## 14. Live Inference Diagnostic Results

The Model Inference Lab was tested on the RTX 2050.

### MobileNetV3-Small

| Metric            |     Result |
| ----------------- | ---------: |
| Execution status  |  COMPLETED |
| Normal CUDA       | 387.159 ms |
| Graph capture     |  25.195 ms |
| Graph E2E         |  49.505 ms |
| Speedup           |     7.821× |
| Peak VRAM         |  29.15 MiB |
| Output validation |     Passed |

### Synthetic Workloads

| Model       | Execution status | Graph speedup |
| ----------- | ---------------- | ------------: |
| MLP         | COMPLETED        |        5.356× |
| CNN         | COMPLETED        |        6.724× |
| Transformer | COMPLETED        |        5.238× |

These are controlled live diagnostic measurements, not additional held-out research results. They should not be combined with the frozen evaluation metrics.

## 15. Software Requirements

The main technologies used include:

| Technology  | Purpose                                |
| ----------- | -------------------------------------- |
| Python      | Main programming language              |
| PyTorch     | Deep learning framework                |
| CUDA        | GPU acceleration                       |
| CUDA Graphs | Captured GPU execution                 |
| Streamlit   | Interactive dashboard                  |
| Plotly      | Interactive visualizations             |
| Pandas      | Experimental data analysis             |
| NumPy       | Numerical operations                   |
| Matplotlib  | Research charts                        |
| Torchvision | Pretrained image-classification models |
| Pillow      | Image loading and processing           |
| Pytest      | Automated testing                      |

## 16. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/4bhi10000/Reducing-AI-Inference-Overhead-with-CUDA-Graphs.git

cd Reducing-AI-Inference-Overhead-with-CUDA-Graphs
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

Use the repository's dependency file if available:

```bash
pip install -r requirements.txt
```

Ensure that the installed PyTorch build is compatible with the local NVIDIA driver and CUDA environment.

### Step 4: Verify GPU Availability

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA Runtime:", torch.version.cuda)
```

### Step 5: Start the Dashboard

```bash
streamlit run dashboard/app.py
```

Open:

```text
http://localhost:8501
```

### Step 6: Run Tests

Run the dashboard tests:

```bash
pytest tests/test_v5_dashboard.py tests/test_model_inference_lab.py -v
```

Run the V5 framework tests:

```bash
pytest tests/v5 -v
```

**Note:** CUDA Graph experiments require a compatible NVIDIA GPU and CUDA-enabled PyTorch installation. CPU-only tests validate software behavior but do not establish GPU performance.

## 17. Repository Structure

The main project structure is organized as follows:

```text
Reducing-AI-Inference-Overhead-with-CUDA-Graphs/
│
├── dashboard/
│   ├── app.py
│   ├── components/
│   │   ├── sidebar.py
│   │   ├── overview.py
│   │   ├── live_execution.py
│   │   ├── decision_explainer.py
│   │   ├── gpu_monitor.py
│   │   ├── research_analytics.py
│   │   ├── cross_gpu_comparison.py
│   │   └── model_inference_lab.py
│   │
│   └── services/
│       ├── v5_adapter.py
│       ├── result_service.py
│       └── inference_lab_service.py
│
├── engine/
│   └── v5/
│       ├── contracts.py
│       ├── hardware_matcher.py
│       ├── calibration_manager.py
│       ├── latency_predictor.py
│       ├── uncertainty_estimator.py
│       ├── confidence_estimator.py
│       ├── decision_engine.py
│       └── v5_executor.py
│
├── models/
│   ├── mlp.py
│   ├── cnn.py
│   └── transformer.py
│
├── benchmarks/
│
├── profiles/
│   ├── rtx2050/
│   └── rtx5060ti/
│
├── results/
│   └── v5/
│       ├── rtx2050/
│       └── rtx5060ti/
│
├── graphs/
│   └── v5/
│       ├── rtx2050/
│       ├── rtx5060ti/
│       └── cross_gpu/
│
├── artifacts/
│   └── v5/
│
├── reports/
│
├── tests/
│   └── v5/
│
└── README.md
```

This is a representative structure; consult the repository for the complete current file tree.

## 18. Research Integrity and Reproducibility

Reproducibility is an important part of this project.

The following practices were used:

- Separate fitting, residual calibration and held-out evaluation data.
- Hardware-specific calibration profiles.
- Frozen calibration profiles for each GPU.
- SHA-256 integrity verification.
- Raw trial preservation.
- Independent evaluation configurations.
- Output equivalence validation.
- Historical experiment preservation.
- CPU-only automated testing.
- Separation of live dashboard measurements from historical research evidence.

### Frozen Profile Checksums

**RTX 2050**

```text
EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3
```

**RTX 5060 Ti**

```text
22280D5B800A9701532285C35BCDDC633D9F11CEC44D3E23E36A2D243132DDB5
```

These checksums identify the frozen calibration profiles used for the respective GPU evaluations.

The evaluation datasets were kept separate from calibration data to prevent held-out evaluation leakage.

## 19. Limitations and Future Improvements

Although the framework demonstrates adaptive execution across multiple workload families and GPUs, several limitations remain.

### Current Limitations

1. Prediction interval coverage is below the intended 90% marginal target for Normal CUDA on both GPUs.
2. The framework makes conservative decisions, missing some opportunities where CUDA Graph would have been faster.
3. Unseen architectures and extrapolated batch sizes may receive LOW confidence.
4. Only two GPU models were evaluated.
5. More hardware platforms and workload families are needed to establish broader generalization.
6. Image-classification workloads are experimental and do not yet have dedicated calibration profiles.
7. Absolute latency and regret values depend on hardware and workload characteristics.

### Future Improvements

- Improve latency prediction accuracy.
- Improve uncertainty calibration and empirical interval coverage.
- Investigate the large RTX 2050 CNN regret outlier.
- Expand hardware-specific calibration to more GPUs.
- Support additional neural network architectures.
- Add dedicated calibration for pretrained image-classification models.
- Investigate more efficient confidence-aware decision policies.
- Evaluate energy efficiency and power consumption alongside latency.
- Improve reproducibility through automated benchmark orchestration.

## 20. Team Members

**Project Team**

| Name          | Role                             |
| ------------- | -------------------------------- |
| Abhijit R H   | Project development and research |
| Sagar P M     | Project development and research |
| Chaitra V     | Project development and research |
| Ishani Goudar | Project development and research |

## 21. Conclusion

This project demonstrates that CUDA Graphs can improve AI inference performance by reducing repeated CPU-side GPU launch overhead. However, the benefit is dependent on workload characteristics, repetition count, graph capture cost and hardware configuration.

To address this problem, we developed a confidence-aware, hardware-specific adaptive CUDA execution framework.

The framework predicts the total execution costs of Normal CUDA and CUDA Graph replay, estimates uncertainty, and selects Graph execution only when the evidence supports a sufficiently safe performance improvement.

The held-out evaluation demonstrated that the framework avoided harmful Graph selections on both the NVIDIA RTX 2050 and RTX 5060 Ti. However, the conservative decision policy also resulted in missed optimization opportunities, and the observed prediction interval coverage revealed that uncertainty estimation still needs improvement.

The project additionally provides a unified dashboard combining live GPU execution, pretrained image classification, synthetic workload testing, hardware monitoring and historical research analytics.

**The central contribution of this project is not simply making CUDA Graphs faster. It is developing an adaptive execution strategy that attempts to determine when CUDA Graphs are beneficial, when they are not, and when the available evidence is insufficient to make a confident decision.**

---

\<p align="center">
&#x20; \<b>Confidence-Aware, Hardware-Specific Adaptive CUDA Execution\</b>
&#x20; \<br/>
&#x20; Intelligent GPU Execution for Reliable AI Inference
&#x20; \<br/>\<br/>
&#x20; Developed by the Project Team
\</p>
