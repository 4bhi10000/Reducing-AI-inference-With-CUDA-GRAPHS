# Confidence-Aware, Hardware-Specific Adaptive CUDA Execution

### An Intelligent Framework for Selecting Between Normal CUDA Execution and CUDA Graph Replay for AI Inference

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1-orange?logo=pytorch)
![CUDA](https://img.shields.io/badge/CUDA-13.0-green?logo=nvidia)
![Platform](https://img.shields.io/badge/Platform-Windows-blue?logo=windows)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red?logo=streamlit)

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [Understanding CUDA and CUDA Graphs](#4-understanding-cuda-and-cuda-graphs)
5. [Proposed System](#5-proposed-system)
6. [System Architecture](#6-system-architecture)
7. [Mathematical Formulation](#7-mathematical-formulation)
8. [Adaptive Decision-Making](#8-adaptive-decision-making)
9. [Confidence Estimation](#9-confidence-estimation)
10. [Technologies Used](#10-technologies-used)
11. [Supported Workloads](#11-supported-workloads)
12. [Hardware Configuration](#12-hardware-configuration)
13. [Experimental Methodology](#13-experimental-methodology)
14. [Evaluation Metrics](#14-evaluation-metrics)
15. [Experimental Results](#15-experimental-results)
16. [Cross-GPU Comparison](#16-cross-gpu-comparison)
17. [Dashboard](#17-dashboard)
18. [Model Inference Lab](#18-model-inference-lab)
19. [Project Structure](#19-project-structure)
20. [Installation and Execution](#20-installation-and-execution)
21. [Advantages](#21-advantages)
22. [Limitations](#22-limitations)
23. [Future Scope](#23-future-scope)
24. [Team Members](#24-team-members)
25. [Conclusion](#25-conclusion)

---

## 1. Introduction

Modern Artificial Intelligence applications use GPUs to perform computationally intensive operations such as matrix multiplication, convolution, and neural network inference.

Although GPUs are extremely powerful, executing many small operations repeatedly can introduce additional overhead.

In normal CUDA execution, the CPU repeatedly submits operations to the GPU. This repeated submission creates launch overhead.

**CUDA Graphs** help reduce this overhead by recording a sequence of GPU operations once and replaying that sequence when required.

However, CUDA Graphs are not always faster.

The initial graph capture process introduces an additional cost. For workloads that execute only a few times, this setup cost may outweigh the performance benefit.

Our project addresses this problem by developing a hardware-specific, confidence-aware adaptive execution framework.

Instead of always choosing CUDA Graphs, our framework estimates the cost of both execution methods and selects the method that is expected to perform better under conservative confidence conditions.

The framework is evaluated using three neural network workload families:

- Multi-Layer Perceptron (MLP)
- Convolutional Neural Network (CNN)
- Transformer

It is evaluated on two different NVIDIA GPUs:

- NVIDIA GeForce RTX 2050
- NVIDIA GeForce RTX 5060 Ti

---

## 2. Problem Statement

Traditional GPU applications often use one execution strategy for every workload.

This is not always efficient because CUDA Graph performance depends on several factors:

- Batch size
- Number of repetitions
- Model architecture
- GPU hardware
- CUDA and PyTorch software environment
- Graph capture and setup overhead

For example:

A workload that executes only once may not benefit from CUDA Graphs because the graph capture cost is paid upfront.

However, a workload repeated hundreds of times may benefit significantly because the capture cost is distributed across many executions.

Therefore, we need an intelligent system that can determine when CUDA Graph execution is actually worthwhile.

**Problem:** Develop an adaptive GPU execution framework that predicts the total cost of Normal CUDA and CUDA Graph execution, estimates prediction uncertainty, and selects CUDA Graphs only when the predicted benefit is sufficiently reliable.

---

## 3. Project Objectives

1. Understand and compare Normal CUDA execution and CUDA Graph replay.
2. Benchmark MLP, CNN, and Transformer workloads.
3. Measure graph capture cost and replay latency separately.
4. Develop a hardware-specific latency prediction system.
5. Estimate uncertainty using prediction intervals.
6. Implement confidence-aware execution decisions.
7. Automatically fall back to Normal CUDA when confidence is insufficient.
8. Validate numerical output equivalence.
9. Evaluate the framework independently on RTX 2050 and RTX 5060 Ti.
10. Develop a dashboard for live GPU execution, monitoring, and research analytics.

---

## 4. Understanding CUDA and CUDA Graphs

### 4.1 What is CUDA?

CUDA is NVIDIA's parallel computing platform that allows programs to use NVIDIA GPUs for general-purpose computation.

Instead of performing every mathematical operation on the CPU, computationally intensive operations can be executed on the GPU.

### 4.2 Normal CUDA Execution

Consider a neural network containing multiple operations:

1. Linear layer
2. ReLU activation
3. Another linear layer
4. Output calculation

In normal execution, the CPU repeatedly submits these operations to the GPU.

Conceptually:

```text
CPU
 |
 | Submit operation
 v
GPU: Linear
 |
 | Submit operation
 v
GPU: ReLU
 |
 | Submit operation
 v
GPU: Linear
 |
 v
Output
```

When the workload repeats, the CPU continues submitting the operations.

This creates repeated CPU-to-GPU launch overhead.

### 4.3 CUDA Graph Execution

CUDA Graphs record a sequence of GPU operations.

Once the graph is captured, it can be replayed multiple times.

```text
Initial Capture
      |
      v
Record GPU Operations
      |
      v
Captured CUDA Graph
      |
      v
Repeated Graph Replay
      |
      v
GPU Output
```

Instead of repeatedly submitting every operation individually, the application can replay the recorded graph.

This can reduce CPU launch overhead.

### 4.4 Why Are CUDA Graphs Not Always Faster?

CUDA Graphs have an initial capture/setup cost.

For example:

| Execution Method | Cost |
|---|---:|
| Normal CUDA per execution | 10 ms |
| Graph capture/setup | 100 ms |
| Graph replay per execution | 5 ms |

For 1 repetition:

- Normal CUDA = 10 ms
- CUDA Graph = 105 ms

Normal CUDA is faster.

For 100 repetitions:

- Normal CUDA = 1,000 ms
- CUDA Graph = 600 ms

CUDA Graphs are faster.

This is why our project uses adaptive execution instead of always selecting CUDA Graphs.

---

## 5. Proposed System

Our system contains an adaptive decision engine that decides between two execution methods:

- Normal CUDA
- CUDA Graph capture and replay

The decision engine considers:

1. Hardware compatibility
2. Workload architecture
3. Batch size
4. Expected repetitions
5. Predicted execution latency
6. Prediction uncertainty
7. Confidence level
8. Safety margin

The system selects CUDA Graph execution only when the evidence is sufficiently reliable.

Otherwise, it uses Normal CUDA as a conservative fallback.

### Main Components

| Component | Responsibility |
|---|---|
| Hardware Matcher | Checks GPU and software compatibility |
| Calibration Manager | Loads and validates hardware-specific calibration data |
| Latency Predictor | Predicts execution costs |
| Uncertainty Estimator | Calculates prediction intervals |
| Confidence Estimator | Determines HIGH, MEDIUM, or LOW confidence |
| Decision Engine | Selects the execution strategy |
| Adaptive Executor | Executes the selected method and handles safe fallback |

---

## 6. System Architecture

```mermaid
flowchart TD
    A[User Input: Model, Batch Size, Repetitions] --> B[Hardware Matcher]
    B --> C[Calibration Manager]
    C --> D[Latency Predictor]
    D --> E[Uncertainty Estimator]
    E --> F[Confidence Estimator]
    F --> G{Confidence HIGH?}
    G -->|No| H[Normal CUDA]
    G -->|Yes| I{Graph Upper Bound + Margin < Normal Lower Bound?}
    I -->|Yes| J[CUDA Graph]
    I -->|No| H
    J --> K[Output Validation]
    H --> K
    K --> L[Execution Result and Explainability Log]
```

### Workflow Explanation

1. The user selects a model and provides batch size and expected repetitions.
2. The hardware matcher identifies the current GPU and software environment.
3. The calibration manager loads the corresponding GPU-specific profile.
4. The latency predictor estimates both execution costs.
5. The uncertainty estimator calculates prediction intervals.
6. The confidence estimator checks whether the predictions are reliable.
7. The decision engine applies the conservative decision rule.
8. The adaptive executor runs the selected execution method.
9. The output is validated and the decision is recorded.

---

## 7. Mathematical Formulation

### 7.1 Important Variables

| Symbol | Meaning |
|---|---|
| \(B\) | Batch size |
| \(N\) | Expected number of repetitions |
| \(\hat{L}_n\) | Predicted Normal CUDA latency per execution |
| \(\hat{L}_g\) | Predicted CUDA Graph replay latency |
| \(\hat{C}_g\) | Predicted graph capture/setup cost |
| \(\hat{T}_n\) | Estimated total Normal CUDA cost |
| \(\hat{T}_g\) | Estimated total CUDA Graph cost |
| \(\Delta\) | Predicted cost difference |

### 7.2 Normal CUDA Total Cost

Normal CUDA executes the workload repeatedly.

The estimated total cost is:

$$
\boxed{\hat{T}_n=N\times\hat{L}_n}
$$

Example:

If one Normal CUDA execution takes 10 ms and the workload runs 100 times:

$$
\hat{T}_n=100\times10
$$

$$
\boxed{\hat{T}_n=1000\text{ ms}}
$$

### 7.3 CUDA Graph Total Cost

CUDA Graph execution includes:

- Initial capture/setup cost.
- Repeated graph replay cost.

The total estimated cost is:

$$
\boxed{\hat{T}_g=\hat{C}_g+N\times\hat{L}_g}
$$

Example:

If graph capture takes 100 ms and each replay takes 5 ms:

$$
\hat{T}_g=100+(100\times5)
$$

$$
\boxed{\hat{T}_g=600\text{ ms}}
$$

### 7.4 Predicted Cost Difference

The difference between both execution methods is:

$$
\boxed{\Delta=\hat{T}_n-\hat{T}_g}
$$

- Positive value: CUDA Graph is predicted to be faster.
- Negative value: Normal CUDA is predicted to be faster.
- Near-zero value: Both methods have similar predicted costs.

### 7.5 Prediction Intervals

A prediction is not always exact.

Therefore, our framework estimates an upper and lower bound for the predicted cost.

For Normal CUDA:

$$
T_n^-=N L_n^-
$$

For CUDA Graph:

$$
T_g^+=C_g^++N L_g^+
$$

Where:

- \(L_n^-\) is the lower bound of Normal CUDA latency.
- \(L_g^+\) is the upper bound of graph replay latency.
- \(C_g^+\) is the upper bound of graph capture cost.

### 7.6 Safety Margin

Our system uses a 5% safety margin:

$$
\boxed{M=0.05\times T_n^-}
$$

CUDA Graph is selected only when:

$$
\boxed{T_g^++M<T_n^-}
$$

This means that even after considering uncertainty and the safety margin, CUDA Graph must still be predicted to be faster.

---

## 8. Adaptive Decision-Making

The system uses three confidence levels.

| Confidence | Meaning | Action |
|---|---|---|
| HIGH | Hardware, workload, calibration and uncertainty evidence satisfy all required checks | Graph may be selected if the cost condition passes |
| MEDIUM | Some evidence exists, but important uncertainty remains | Normal CUDA |
| LOW | Missing, mismatched, transferred or insufficient evidence | Normal CUDA |

### Important Safety Rules

- Transferred hardware profiles cannot receive HIGH confidence.
- Unknown architectures cannot receive HIGH confidence.
- Extrapolated batch sizes cannot receive HIGH confidence.
- Insufficient calibration observations prevent HIGH confidence.
- Runtime graph failures must be handled safely.
- Normal CUDA is the conservative fallback when the workload is safe to repeat.

The decision engine also records an explanation for each decision.

---

## 9. Confidence Estimation

Our framework uses split-conformal prediction intervals based on log-space residuals.

The residual is:

$$
r_i=\ln\left(\frac{y_i}{\hat{y}_i}\right)
$$

Where:

- \(y_i\) is the measured latency.
- \(\hat{y}_i\) is the predicted latency.

The calibration process calculates:

$$
k=\lceil(n+1)\times0.90\rceil
$$

For 30 calibration observations:

$$
k=\lceil31\times0.90\rceil=28
$$

The corresponding absolute residual is used to calculate the interval factor:

$$
F=e^q
$$

The prediction interval becomes:

$$
\boxed{
\left[\frac{\hat{y}}{F},\hat{y}F\right]
}
$$

Our minimum calibration requirement is 30 independent out-of-sample residuals per component.

**Important:** The 90% marginal interval target is not a guarantee of 90% joint coverage across all components. Our experiments also show that actual coverage can fall below the target.

---

## 10. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Neural network execution |
| CUDA | GPU acceleration |
| CUDA Graphs | Capturing and replaying GPU operations |
| NumPy | Numerical computations |
| Pandas | Data processing and analysis |
| Matplotlib | Research graphs |
| Plotly | Interactive dashboard charts |
| Streamlit | Dashboard development |
| Pytest | Automated testing |
| Git and GitHub | Version control and project hosting |
| NVIDIA-SMI | GPU monitoring |

---

## 11. Supported Workloads

Our research framework evaluates three workload families.

### 11.1 Multi-Layer Perceptron (MLP)

An MLP consists of fully connected layers.

It is useful for studying matrix multiplication and repeated GPU operations.

### 11.2 Convolutional Neural Network (CNN)

A CNN uses convolutional operations to extract spatial features.

It helps evaluate workloads with different computational characteristics.

### 11.3 Transformer

Transformers use attention mechanisms and matrix operations.

They provide a different workload pattern from MLPs and CNNs.

These models are used as synthetic research workloads. Their purpose is to compare execution strategies, not to demonstrate real-world classification accuracy.

---

## 12. Hardware Configuration

Our framework was evaluated independently on two NVIDIA GPUs.

| Specification | RTX 2050 | RTX 5060 Ti |
|---|---|---|
| GPU | NVIDIA GeForce RTX 2050 | NVIDIA GeForce RTX 5060 Ti |
| VRAM | 4 GB | 16 GB |
| Compute Capability | 8.6 | 12.0 |
| CUDA Runtime | 13.0 | 13.0 |
| PyTorch | 2.14.1+cu130 | 2.14.1+cu130 |
| Operating System | Windows | Windows |

Each GPU has its own frozen calibration profile.

This is important because performance characteristics differ between hardware devices.

---

## 13. Experimental Methodology

The final research evaluation follows three independent data partitions:

| Dataset | Purpose |
|---|---|
| D_fit | Fits the latency prediction model |
| D_res | Estimates prediction uncertainty |
| D_eval | Evaluates the final decision system |

The evaluation dataset is not used to calibrate prediction intervals.

### Calibration

- 405 configurations per GPU.
- 2,835 raw calibration trials per GPU.
- 30 observations per residual distribution.
- Three workload families.
- Hardware-specific profiles.

### Held-Out Evaluation

- 36 configurations per GPU.
- 252 raw evaluation trials per GPU.
- Three workload families.
- Multiple batch sizes and repetition counts.
- Output-equivalence validation.

### Evaluation Integrity

The following checks were performed:

- Frozen profile SHA-256 verification.
- Calibration manifest verification.
- Evaluation manifest verification.
- D_fit, D_res and D_eval separation checks.
- Historical experiment integrity checks.
- Numerical output validation.

No held-out evaluation measurements were used to modify the frozen calibration profiles.

---

## 14. Evaluation Metrics

The project uses multiple metrics because decision accuracy alone cannot describe the complete performance of an adaptive execution system.

### 14.1 Decision Accuracy

Measures how often the selected execution method matches the method that actually has the lower measured total cost.

$$
Accuracy=\frac{\text{Correct Decisions}}{\text{Total Decisions}}\times100
$$

Higher accuracy indicates better decision classification.

### 14.2 Harmful Graph Selections

A harmful Graph selection occurs when the system selects CUDA Graph even though Normal CUDA is actually faster.

This is particularly important because the framework aims to avoid confidently selecting a slower execution method.

**Observed result:** Zero harmful Graph selections across the 72 held-out decisions.

This is an experimental result, not a guarantee for unseen workloads.

### 14.3 Conservative Normal Selections

A conservative Normal selection occurs when the system selects Normal CUDA even though CUDA Graph would actually have been faster.

This avoids a potentially unsafe Graph decision but sacrifices possible performance improvement.

### 14.4 Performance Regret

Regret measures the additional time spent compared with the faster execution method.

$$
R_i=T_{\text{selected},i}-T_{\text{best},i}
$$

Total regret:

$$
R_{\text{total}}=\sum_{i=1}^{n}R_i
$$

Mean regret:

$$
R_{\text{mean}}=\frac{R_{\text{total}}}{n}
$$

Lower regret is better.

### 14.5 Normalized Regret

Normalized regret expresses the extra cost as a proportion of the best measured execution cost.

$$
NR_i=
\frac{T_{\text{selected},i}-T_{\text{best},i}}
{T_{\text{best},i}}\times100
$$

This helps compare workloads with different absolute execution times.

### 14.6 Speedup

Speedup measures how many times faster one execution method is compared with another.

$$
Speedup=\frac{T_{\text{Normal}}}{T_{\text{Graph}}}
$$

Example:

If Normal CUDA takes 100 ms and CUDA Graph takes 20 ms:

$$
Speedup=\frac{100}{20}=5\times
$$

### 14.7 Graph Selection Rate

Measures the percentage of workloads for which the decision engine selects CUDA Graph.

$$
Graph\ Selection\ Rate=
\frac{\text{Graph Selections}}{\text{Total Decisions}}\times100
$$

A high selection rate is not automatically better. The objective is to select Graph only when the predicted benefit is reliable.

### 14.8 Actual Graph Win Rate

Measures how frequently CUDA Graph is actually faster in the held-out measurements.

$$
Graph\ Win\ Rate=
\frac{\text{Configurations where Graph is faster}}
{\text{Total Configurations}}\times100
$$

### 14.9 Prediction Interval Coverage

Coverage measures how frequently the measured value falls inside the predicted interval.

$$
Coverage=
\frac{\text{Measurements inside intervals}}
{\text{Total measurements}}\times100
$$

Higher coverage generally indicates better uncertainty calibration, provided the intervals are not unnecessarily wide.

### 14.10 GPU Utilization

Measures how actively the GPU is being used during the monitoring window.

Higher utilization can indicate more active GPU work, but does not independently prove better performance.

### 14.11 GPU Memory Usage

Measures the amount of GPU memory being used.

This helps identify memory pressure and resource requirements.

### 14.12 GPU Temperature

Measures the GPU operating temperature.

It provides context for thermal conditions during benchmarking.

### 14.13 GPU Power Consumption

Measures GPU power usage.

It helps understand the power characteristics of the workload.

### 14.14 Output Equivalence

Checks whether Normal CUDA and CUDA Graph produce numerically equivalent outputs.

A performance improvement is meaningful only if the computation remains correct.

---

## 15. Experimental Results

The final held-out evaluation contains 36 configurations on each GPU.

### 15.1 RTX 2050 Results

| Metric | Result |
|---|---:|
| Total configurations | 36 |
| Decision accuracy | 72.22% |
| Correct Graph selections | 9 |
| Correct Normal selections | 17 |
| Harmful Graph selections | 0 |
| Conservative Normal selections | 10 |
| Graph selection rate | 25.00% |
| Actual Graph win rate | 52.78% |
| Total regret | 1309.8393 ms |
| Mean regret | 36.3844 ms |
| Maximum regret | 638.8130 ms |

### 15.2 RTX 5060 Ti Results

| Metric | Result |
|---|---:|
| Total configurations | 36 |
| Decision accuracy | 66.67% |
| Correct Graph selections | 10 |
| Correct Normal selections | 14 |
| Harmful Graph selections | 0 |
| Conservative Normal selections | 12 |
| Graph selection rate | 27.78% |
| Actual Graph win rate | 61.11% |
| Total regret | 217.3509 ms |
| Mean regret | 6.0375 ms |
| Maximum regret | 59.4553 ms |

### 15.3 Important Findings

- Both GPUs recorded zero harmful Graph selections.
- The RTX 2050 achieved higher decision accuracy.
- The RTX 5060 Ti achieved lower absolute regret in its own evaluation.
- Both GPUs made conservative Normal CUDA decisions that missed some possible Graph speedups.
- The RTX 2050 recorded a particularly large regret on the CNN workload at batch size 32 and 1,000 repetitions.
- The framework prioritizes avoiding harmful decisions over maximizing Graph selection frequency.

**Note:** Absolute regret in milliseconds should not be interpreted as a direct hardware ranking because the GPUs have different latency scales and workload-level effects.

---

## 16. Cross-GPU Comparison

| Metric | RTX 2050 | RTX 5060 Ti |
|---|---:|---:|
| Decision Accuracy | 72.22% | 66.67% |
| Harmful Graph Selections | 0 | 0 |
| Conservative Normal Selections | 10 | 12 |
| Mean Normalized Regret | 26.04% | 23.62% |
| Median Normalized Regret | 0.00% | 0.00% |
| Graph Selection Rate | 25.00% | 27.78% |

### High-Confidence Prediction Interval Coverage

| Interval | RTX 2050 | RTX 5060 Ti |
|---|---:|---:|
| Normal CUDA | 41.67% | 79.17% |
| Graph E2E | 95.83% | 100.00% |
| Joint | 41.67% | 79.17% |

The Normal CUDA intervals did not achieve the intended 90% empirical coverage target on either GPU.

This is an important research limitation.

It indicates that the uncertainty estimation method requires further improvement, especially for Normal CUDA predictions.

### Cross-GPU Interpretation

The results show why hardware-specific calibration matters.

A prediction profile developed on one GPU should not automatically be assumed to work equally well on another GPU.

The framework therefore uses independent hardware-specific profiles rather than silently transferring calibration data between devices.

---

## 17. Dashboard

The project includes an interactive Streamlit dashboard that combines live GPU execution with research analytics.

### Dashboard Modules

| Module | Function |
|---|---|
| Overview | Displays the project summary and important results |
| Live Adaptive Execution | Runs workloads using the adaptive execution engine |
| Adaptive Decision Engine | Explains confidence levels and execution decisions |
| GPU Monitor | Displays live GPU telemetry |
| Research Analytics | Displays historical evaluation results and metrics |
| GPU Performance Comparison | Compares RTX 2050 and RTX 5060 Ti |
| Model Inference Lab | Allows image classification and synthetic workload experiments |

### Dashboard Capabilities

- Live GPU monitoring.
- Normal CUDA versus CUDA Graph execution.
- Model and batch-size selection.
- Execution-time comparison.
- Prediction intervals.
- Confidence and decision explanations.
- Historical experiment analysis.
- Cross-GPU comparison.
- Interactive charts.

The dashboard separates live execution measurements from frozen historical research evidence.

Live experiments must not be presented as replacements for the held-out research evaluation.

---

## 18. Model Inference Lab

The Model Inference Lab extends the dashboard with two experimental modes.

### Tab A: Pretrained Image Classification

Supports image classification using pretrained architectures such as:

- ResNet-18
- MobileNetV3-Small

Users can upload an image and compare inference execution methods.

The lab supports compatible pretrained weights.

It is important to distinguish image-classification inference from the synthetic MLP, CNN and Transformer research workloads.

These pretrained image models are experimental and are not calibrated using the frozen V5 research profiles.

### Tab B: Synthetic Tensor Workload Testing

Allows users to test:

- MLP workloads.
- CNN workloads.
- Transformer workloads.

Users can compare Normal CUDA, CUDA Graph and adaptive execution.

The lab also provides performance comparisons and execution history.

---

## 19. Project Structure

The following is a high-level view of the major project directories.

```text
Reducing-AI-Inference-Overhead-with-CUDA-Graphs/
│
├── dashboard/
│   ├── app.py
│   ├── components/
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
│       ├── inference_lab_service.py
│       └── result_service.py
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
│       ├── rtx2050/
│       ├── rtx5060ti/
│       └── cross_gpu/
│
├── reports/
│
├── tests/
│   ├── v5/
│   ├── test_v5_dashboard.py
│   └── test_model_inference_lab.py
│
├── README.md
└── requirements.txt
```

This is a high-level project map. Individual benchmark scripts and supporting files are omitted for readability.

---

## 20. Installation and Execution

### Prerequisites

- Windows 10/11.
- NVIDIA GPU.
- Compatible NVIDIA driver.
- Python 3.11 or newer supported by the installed dependencies.
- CUDA-compatible PyTorch installation.

### Step 1: Clone the Repository

```bash
git clone https://github.com/4bhi10000/Reducing-AI-Inference-Overhead-with-CUDA-Graphs.git
```

### Step 2: Open the Project

```bash
cd Reducing-AI-Inference-Overhead-with-CUDA-Graphs
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

Install a compatible CUDA-enabled PyTorch build if it is not already included in the requirements.

### Step 5: Verify GPU Availability

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

### Step 6: Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

Open:

```text
http://localhost:8501
```

### Step 7: Run CPU-Only Tests

```bash
pytest tests/test_v5_dashboard.py -v
pytest tests/test_model_inference_lab.py -v
pytest tests/v5 -v
```

**Important:** Live GPU execution requires a compatible NVIDIA GPU environment. CPU-only tests do not perform CUDA benchmarking.

---

## 21. Advantages

1. Adaptive selection between Normal CUDA and CUDA Graph execution.
2. Hardware-specific calibration.
3. Prediction intervals instead of relying only on point estimates.
4. Conservative decision-making.
5. Explainable execution decisions.
6. Automatic safe fallback for supported repeatable workloads.
7. Numerical output validation.
8. Evaluation across different neural network workload families.
9. Separate held-out research evaluation.
10. Interactive dashboard for execution and analytics.

---

## 22. Limitations

The project has several important limitations.

1. Only two GPU devices were evaluated.
2. The evaluation contains 36 held-out configurations per GPU.
3. Normal CUDA prediction interval coverage was below the intended 90% target.
4. Conservative fallback decisions sacrifice some potential speedups.
5. New architectures and extrapolated batch sizes may not receive HIGH confidence.
6. The results are based on synthetic tensor workloads for the primary adaptive research evaluation.
7. Image classification models in the Model Inference Lab are experimental and are not covered by the frozen V5 calibration.
8. Zero harmful Graph selections in the current evaluation does not guarantee zero harmful selections on future workloads.
9. Results can vary with GPU temperature, software versions, system load and hardware characteristics.

These limitations are important when interpreting the results and planning further research.

---

## 23. Future Scope

Possible improvements include:

- Improving Normal CUDA uncertainty calibration.
- Increasing the number of GPUs used for evaluation.
- Testing additional neural network architectures.
- Expanding the held-out workload configurations.
- Improving prediction accuracy for unseen batch sizes.
- Exploring more advanced uncertainty estimation methods.
- Integrating additional inference frameworks.
- Studying energy consumption alongside execution latency.
- Investigating dynamic workload changes during runtime.

---

## 24. Team Members

**Project Team – KLE Technological University**

| Sl. No. | Name |
|---:|---|
| 1 | Chaitra V |
| 2 | Abhijit R H |
| 3 | Sagar P M |
| 4 | Ishani Goudar |

---

## 25. Conclusion

This project presents a confidence-aware, hardware-specific adaptive CUDA execution framework that determines whether Normal CUDA execution or CUDA Graph replay is more suitable for a given AI inference workload.

Instead of assuming that CUDA Graphs are always faster, the framework considers graph capture overhead, replay latency, batch size, expected repetitions, hardware compatibility and prediction uncertainty.

The system uses a conservative decision rule and selects CUDA Graph execution only when the predicted cost advantage satisfies the required confidence and safety conditions.

The final evaluation across RTX 2050 and RTX 5060 Ti recorded zero harmful Graph selections across 72 held-out decisions. However, conservative decisions resulted in missed performance opportunities, and Normal CUDA prediction interval coverage remained below the intended 90% target.

The project demonstrates that effective GPU optimization is not simply about selecting the fastest execution method. It is about selecting an execution strategy that is appropriate for the workload, hardware and available prediction evidence.

**The central contribution of this work is an explainable, hardware-specific adaptive execution framework that balances performance improvement with decision reliability.**

---

### References

1. NVIDIA, *CUDA C++ Programming Guide – CUDA Graphs*. https://docs.nvidia.com/cuda/cuda-c-programming-guide/
2. PyTorch, *Accelerating PyTorch with CUDA Graphs*. https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/
3. PyTorch Documentation. https://pytorch.org/docs/stable/
4. NVIDIA CUDA Documentation. https://docs.nvidia.com/cuda/
5. Streamlit Documentation. https://docs.streamlit.io/

---

**Developed as a Parallel and GPU Computing project at KLE Technological University.**