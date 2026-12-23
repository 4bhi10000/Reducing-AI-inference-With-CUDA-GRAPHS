<div align="center">

# Confidence-Aware, Hardware-Specific Adaptive CUDA Execution

### An intelligent framework for choosing between Normal CUDA execution and CUDA Graph replay for AI inference

**KLE Technological University · Computer Science and Artificial Intelligence**

[![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-ee4c2c?logo=pytorch)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-13.0-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit)](https://streamlit.io/)
[![Platform](https://img.shields.io/badge/Platform-Windows-0078D4?logo=windows)](https://www.microsoft.com/windows)

</div>

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [The Problem](#2-the-problem)
3. [Our Solution](#3-our-solution)
4. [How CUDA Graphs Work](#4-how-cuda-graphs-work)
5. [System Architecture](#5-system-architecture)
6. [Adaptive Decision-Making](#6-adaptive-decision-making)
7. [Mathematical Formulation](#7-mathematical-formulation)
8. [Confidence and Uncertainty Estimation](#8-confidence-and-uncertainty-estimation)
9. [Hardware and Experimental Setup](#9-hardware-and-experimental-setup)
10. [Research Evaluation and Results](#10-research-evaluation-and-results)
11. [Understanding the Metrics](#11-understanding-the-metrics)
12. [Dashboard](#12-dashboard)
13. [Model Inference Lab](#13-model-inference-lab)
14. [Project Structure](#14-project-structure)
15. [Installation and Setup](#15-installation-and-setup)
16. [Running the Application](#16-running-the-application)
17. [Limitations](#17-limitations)
18. [Team Members](#18-team-members)
19. [Conclusion](#19-conclusion)

---

## 1. Project Overview

AI inference often executes the same sequence of GPU operations repeatedly. Each operation may require the CPU to launch work on the GPU. For workloads containing many small operations, the time spent launching operations can become a significant part of the total execution time.

**CUDA Graphs** help reduce this overhead by capturing a sequence of GPU operations and replaying that sequence. However, graph capture has an initial setup cost, and graph replay is not automatically faster for every workload.

This project develops a **confidence-aware, hardware-specific adaptive execution framework**. It estimates the total cost of both execution approaches and chooses CUDA Graph replay only when the available evidence indicates that it is safely beneficial. Otherwise, it uses Normal CUDA execution.

The project also includes a Streamlit dashboard for live execution, GPU monitoring, decision explanations, historical research analytics, and hardware comparisons.

### Main objectives

- Compare Normal CUDA execution with CUDA Graph replay.
- Study how batch size, workload architecture, and repetition count affect performance.
- Account for CUDA Graph capture/setup overhead.
- Make execution decisions using hardware-specific profiles.
- Estimate prediction uncertainty rather than relying only on point predictions.
- Prefer safe Normal CUDA execution when confidence is insufficient.
- Evaluate the approach on two different NVIDIA GPUs.
- Present live execution and research results through one dashboard.

---

## 2. The Problem

Consider an AI model that must process the same type of input many times.

There are two possible ways to execute it:

**Normal CUDA:** The CPU repeatedly launches the operations needed by the model.

**CUDA Graph replay:** The operations are captured once and then replayed as a graph.

CUDA Graph replay can save repeated launch overhead, but the first capture takes time. If the workload runs only a few times, the setup cost may be greater than the time saved.

The best choice therefore depends on several factors:

- **Batch size (`B`):** How many inputs are processed together.
- **Repetition count (`N`):** How many times the workload is expected to run.
- **Model architecture:** MLP, CNN, Transformer, or another supported workload.
- **GPU hardware:** Different GPUs have different execution characteristics.
- **Capture cost:** The one-time cost of preparing the CUDA Graph.
- **Prediction uncertainty:** How reliable the estimated execution costs are.

A fixed rule such as “always use CUDA Graphs” cannot account for all these factors.

---

## 3. Our Solution

Our framework estimates the total execution cost of both approaches:

1. Estimate the cost of running the workload normally.
2. Estimate the CUDA Graph capture/setup cost.
3. Estimate the cost of each graph replay.
4. Include uncertainty bounds around the predictions.
5. Apply a safety margin.
6. Select CUDA Graph only when the conservative comparison passes and confidence is HIGH.
7. Otherwise, fall back to Normal CUDA.

The framework uses a **cost-based decision engine**, not a machine-learning classifier trained to choose between the two modes. Its prediction and uncertainty components use measured benchmark data and hardware-specific calibration profiles.

### High-level workflow

```text
             User workload
                   |
                   v
       Read workload and GPU details
                   |
                   v
       Load compatible hardware profile
                   |
                   v
       Estimate Normal CUDA total cost
                   |
                   v
       Estimate Graph capture + replay cost
                   |
                   v
        Calculate uncertainty intervals
                   |
                   v
         Check confidence and safety
                   |
           +-------+-------+
           |               |
       HIGH confidence   Not HIGH
       and safe benefit      |
           |                |
           v                v
      CUDA Graph         Normal CUDA
        replay             fallback
           |                |
           +-------+--------+
                   |
                   v
          Execute and record result
```

---

## 4. How CUDA Graphs Work

### 4.1 Normal CUDA execution

In ordinary execution, the CPU launches GPU operations as the program progresses. For a workload with many small operations, repeatedly issuing launch commands can add overhead.

### 4.2 CUDA Graph execution

CUDA Graphs capture a sequence of GPU operations. Once captured, the graph can be replayed instead of launching every operation individually from the CPU again.

<details>
<summary><strong>Conceptual illustration</strong></summary>

```text
NORMAL CUDA
CPU -> launch operation 1 -> GPU
CPU -> launch operation 2 -> GPU
CPU -> launch operation 3 -> GPU
CPU -> launch operation 4 -> GPU

CUDA GRAPH
CPU -> capture operations 1, 2, 3, 4
                  |
                  v
             CUDA Graph
                  |
             replay graph
                  |
                  v
             GPU executes
```

</details>

### 4.3 Why capture cost matters

Graph execution has an initial capture/setup cost. If the graph is replayed many times, that cost can be spread across more executions. If it is replayed only a few times, the setup cost may not be recovered.

For this reason, our framework compares **total cost over the expected number of repetitions**, rather than comparing replay latency alone.

---

## 5. System Architecture

The project is organized into several cooperating components.

| Component | Responsibility |
|---|---|
| Workload profiler | Collects workload characteristics and execution information |
| Hardware matcher | Checks whether a profile matches the current GPU and software environment |
| Latency predictor | Estimates Normal CUDA, Graph replay, and capture/setup costs |
| Calibration manager | Loads and validates hardware-specific calibration data |
| Uncertainty estimator | Builds conservative prediction intervals from calibration residuals |
| Confidence estimator | Determines whether the available evidence is sufficient |
| Decision engine | Applies confidence checks and the safety condition |
| Normal CUDA executor | Runs the workload using ordinary CUDA execution |
| CUDA Graph executor | Captures and replays a compatible CUDA Graph |
| V5 adaptive executor | Coordinates selection, execution, validation, and result reporting |
| Streamlit dashboard | Displays live execution and research analytics |

### Main execution flow

The dashboard sends the selected workload to the adaptive execution service. The service checks the hardware profile, predicts costs, evaluates confidence, and asks the decision engine to select a safe execution path.

The chosen executor runs the workload. Where supported, eager and graph outputs are compared to check numerical equivalence. Execution results and decision explanations are then returned to the dashboard.

---

## 6. Adaptive Decision-Making

### 6.1 Inputs used by the decision engine

| Input | Explanation |
|---|---|
| GPU identity | Identifies the target hardware |
| Software environment | CUDA, PyTorch, driver and related compatibility information |
| Workload family | MLP, CNN, Transformer, or another registered workload |
| Batch size (`B`) | Number of inputs processed together |
| Repetition count (`N`) | Expected number of executions |
| Normal latency estimate | Predicted time for one Normal CUDA execution |
| Graph replay estimate | Predicted time for one graph replay |
| Capture/setup estimate | Predicted one-time graph preparation cost |
| Calibration evidence | Residual data used to estimate uncertainty |

### 6.2 Confidence levels

| Confidence | Meaning | System behaviour |
|---|---|---|
| HIGH | Compatible native profile, supported workload/range, sufficient calibration evidence, valid intervals, and conservative benefit | CUDA Graph may be selected if the safety condition passes |
| MEDIUM | Some evidence of benefit exists, but evidence is incomplete or uncertain | Normal CUDA fallback |
| LOW | Missing or mismatched profile, transferred profile, unsupported workload, extrapolation, insufficient residual data, or invalid interval | Normal CUDA fallback |

A transferred profile may be useful for diagnostic comparison, but it is not eligible for HIGH confidence.

### 6.3 Why the system prefers a safe fallback

A wrong Graph decision can make execution slower than Normal CUDA. When the framework cannot establish a sufficiently reliable benefit, it chooses Normal CUDA.

This is intentional: the goal is not to maximize the number of Graph selections. The goal is to avoid harmful decisions while keeping the performance penalty of conservative decisions under observation.

---

## 7. Mathematical Formulation

All latency and cost values in this section are measured in time units, typically milliseconds.

### 7.1 Important variables

| Symbol | Meaning |
|---|---|
| $B$ | Batch size |
| $N$ | Expected number of repetitions |
| $\hat{L}_n$ | Predicted Normal CUDA latency per execution |
| $\hat{L}_g$ | Predicted CUDA Graph replay latency |
| $\hat{C}_g$ | Predicted graph capture/setup cost |
| $\hat{T}_n$ | Estimated total Normal CUDA cost |
| $\hat{T}_g$ | Estimated total CUDA Graph cost |
| $\Delta$ | Predicted cost difference |
| $M$ | Safety margin |

### 7.2 Normal CUDA total cost

Normal CUDA runs the workload normally for all expected repetitions.

$$
\hat{T}_n = N \times \hat{L}_n
$$

**Example:** If one Normal CUDA execution is estimated to take 10 ms and the workload runs 100 times:

$$
\hat{T}_n = 100 \times 10 = 1000\text{ ms}
$$

### 7.3 CUDA Graph total cost

CUDA Graph execution includes the initial capture/setup cost and the cost of replaying the graph.

$$
\hat{T}_g = \hat{C}_g + N \times \hat{L}_g
$$

**Example:** If capture takes 100 ms and each replay takes 5 ms:

$$
\hat{T}_g = 100 + (100 \times 5)
$$

$$
\hat{T}_g = 600\text{ ms}
$$

In this simplified example, the estimated Graph total cost is lower than the Normal CUDA total cost.

### 7.4 Predicted cost difference

$$
\Delta = \hat{T}_n - \hat{T}_g
$$

- If $\Delta$ is positive, the predicted Graph total cost is lower.
- If $\Delta$ is negative, the predicted Normal CUDA total cost is lower.
- A positive point prediction alone is not enough to select Graph; uncertainty and safety checks are also required.

### 7.5 Prediction intervals

A point prediction is one estimated value. In practice, predictions can be wrong. The system therefore calculates conservative upper and lower cost bounds.

Normal CUDA lower bound:

$$
T_n^- = N \times L_n^-
$$

Graph upper bound:

$$
T_g^+ = C_g^+ + N \times L_g^+
$$

Here, the superscript minus means a lower bound, and the superscript plus means an upper bound.

### 7.6 Safety margin

The framework uses a 5% safety margin based on the Normal CUDA lower cost bound:

$$
M = 0.05 \times T_n^-
$$

### 7.7 Conservative Graph selection condition

CUDA Graph is considered only when:

$$
T_g^+ + M < T_n^-
$$

In simple words:

> Even after using the conservative Graph cost estimate and adding a safety margin, Graph must still be predicted to cost less than the conservative Normal CUDA estimate.

This rule is deliberately cautious.

---

## 8. Confidence and Uncertainty Estimation

### 8.1 Why uncertainty is necessary

Suppose a predictor estimates that Graph execution will take 5 ms. That estimate is not guaranteed to be exactly correct. A reliable system should consider how far predictions have differed from actual measurements in comparable conditions.

The framework uses calibration residuals to construct multiplicative prediction intervals.

### 8.2 Multiplicative log-space residual

For an observed value $y$ and predicted value $\hat{y}$:

$$
r = \ln\left(\frac{y}{\hat{y}}\right)
$$

The logarithm makes over-prediction and under-prediction comparable on a multiplicative scale.

### 8.3 Split conformal quantile

The project uses a 90% absolute-residual quantile. For $n$ calibration residuals:

$$
k = \left\lceil (n+1)\times 0.90 \right\rceil
$$

The selected quantile is the $k$-th ordered absolute residual, subject to the implementation's validity checks.

For the project's minimum of 30 residual observations:

$$
k = \left\lceil 31\times0.90 \right\rceil = 28
$$

### 8.4 Uncertainty factor and interval

If the selected absolute-residual quantile is $q$, the multiplicative factor is:

$$
F = e^q
$$

The prediction interval is:

$$
\left[\frac{\hat{y}}{F},\ \hat{y}\times F\right]
$$

The interval expands when calibration residuals indicate greater uncertainty.

### 8.5 Calibration data separation

The research separates data into three partitions:

| Partition | Purpose |
|---|---|
| $D_{\text{fit}}$ | Fit the latency predictor |
| $D_{\text{res}}$ | Estimate uncertainty using held-out residuals |
| $D_{\text{eval}}$ | Final held-out evaluation |

The final evaluation set is not used to calibrate the uncertainty intervals. This separation helps prevent evaluation leakage.

**Important:** 90% marginal interval construction does not automatically mean 90% joint coverage across all cost components. The observed coverage is reported in the results rather than assumed.

---

## 9. Hardware and Experimental Setup

The framework was evaluated on two NVIDIA GPUs.

| Specification | Laptop GPU | College PC GPU |
|---|---|---|
| GPU | NVIDIA GeForce RTX 2050 | NVIDIA GeForce RTX 5060 Ti |
| VRAM | 4 GB | 16 GB |
| Compute capability | 8.6 | 12.0 |
| CUDA runtime used | 13.0 | 13.0 |
| PyTorch used | 2.14.1+cu130 | 2.14.1+cu130 |

The two GPUs have different hardware characteristics. Each has its own native calibration profile. The framework does not assume that a profile calibrated on one GPU is automatically valid on another.

### Workload families

The generalized framework includes three synthetic inference workload families:

- **MLP:** Multi-Layer Perceptron, consisting of connected linear layers.
- **CNN:** Convolutional Neural Network, using convolution operations to process spatial features.
- **Transformer:** A model family that uses attention and related tensor operations.

These benchmark workloads are used to study execution behaviour. They should not be confused with a trained image-classification model or a real-world accuracy benchmark.

---

## 10. Research Evaluation and Results

The following figures summarize the frozen held-out evaluation evidence. Each GPU was evaluated against its own hardware-specific calibration profile.

### 10.1 Decision results

| Metric | RTX 2050 | RTX 5060 Ti |
|---|---:|---:|
| Held-out configurations | 36 | 36 |
| Raw evaluation trials | 252 | 252 |
| Decision accuracy | 72.22% (26/36) | 66.67% (24/36) |
| Harmful Graph selections | 0 | 0 |
| Conservative Normal selections | 10 | 12 |
| Graph selection rate | 25.00% | 27.78% |
| Actual Graph win rate | 52.78% | 61.11% |

### 10.2 Decision accuracy

![Decision accuracy comparison](graphs/v5/cross_gpu/01_decision_accuracy_comparison.png)

Decision accuracy measures how often the framework's choice matched the faster execution mode observed in the evaluation.

### 10.3 Harmful and conservative decisions

![Harmful versus conservative decisions](graphs/v5/cross_gpu/02_harmful_vs_conservative_decisions.png)

- A **harmful Graph selection** occurs when Graph is selected but Normal CUDA would have been faster.
- A **conservative Normal selection** occurs when the framework selects Normal CUDA even though Graph would have been faster.

Both matter. Harmful selections can waste time; conservative selections leave possible speedups unused.

### 10.4 Normalized regret

![Normalized regret comparison](graphs/v5/cross_gpu/03_normalized_regret_comparison.png)

Normalized regret expresses the cost penalty of the selected mode relative to the faster measured alternative. It is more suitable than comparing raw milliseconds across different GPUs, because their absolute execution times differ.

The reported mean normalized regret was:

- RTX 2050: **26.04%**
- RTX 5060 Ti: **23.62%**

### 10.5 Confidence distribution

![Confidence distribution](graphs/v5/cross_gpu/04_confidence_distribution_comparison.png)

Confidence levels describe the quality and compatibility of the evidence available to the decision engine. LOW-confidence cases use the safe Normal CUDA fallback.

### 10.6 High-confidence interval coverage

![High-confidence interval coverage](graphs/v5/cross_gpu/05_high_confidence_interval_coverage.png)

| GPU | Normal CUDA coverage | Graph E2E coverage | Joint coverage |
|---|---:|---:|---:|
| RTX 2050 | 41.67% | 95.83% | 41.67% |
| RTX 5060 Ti | 79.17% | 100.00% | 79.17% |

These observed results are important limitations. In particular, Normal CUDA interval coverage was below the intended 90% level on both GPUs. The framework must not claim that its target coverage was achieved.

### 10.7 Workload-level regret

![Workload normalized regret](graphs/v5/cross_gpu/06_workload_normalized_regret_comparison.png)

This chart helps identify whether the decision policy behaves differently across MLP, CNN, and Transformer workloads.

### 10.8 Graph selection versus actual Graph win rate

![Graph selection versus actual win rate](graphs/v5/cross_gpu/07_workload_graph_selection_vs_win_rate.png)

A gap between Graph selection rate and actual Graph win rate indicates that the framework is conservative and does not select Graph for every case where it might be faster.

### 10.9 Important interpretation

The RTX 2050 achieved higher decision accuracy than the RTX 5060 Ti in this evaluation, but its total regret in milliseconds was also higher. The RTX 2050 maximum regret was 638.8130 ms, associated with the CNN workload at batch size 32 and repetition count 1000.

Raw regret in milliseconds should not be compared as if both GPUs had the same latency scale. Normalized regret and per-device results provide a more meaningful comparison.

The evaluation recorded zero harmful Graph selections on both devices. This is encouraging for safety, but it does not prove that harmful selections can never occur. The evaluation contains a finite number of configurations.

---

## 11. Understanding the Metrics

This section explains the measurements used in the project in straightforward language.

| Metric | What it tells us | Why it matters |
|---|---|---|
| **Latency (ms)** | How long one execution takes | Lower latency means a faster execution |
| **Capture time (ms)** | Time needed to capture and prepare a CUDA Graph | Graph setup can be expensive |
| **Graph E2E cost (ms)** | Capture cost plus all graph replay costs for the measured repetitions | Shows the complete cost of using Graph |
| **Speedup (×)** | How many times faster one approach is than another | Values above 1× indicate the numerator approach is faster, according to the stated comparison |
| **Decision accuracy (%)** | Percentage of decisions matching the faster measured mode | Measures decision correctness |
| **Harmful Graph selections** | Cases where Graph was selected but Normal CUDA was faster | Measures risky wrong-way decisions |
| **Conservative Normal selections** | Cases where Normal was selected although Graph was faster | Shows missed opportunities |
| **Decision regret** | Extra time paid compared with the faster measured choice | Measures the cost of a wrong or conservative choice |
| **Normalized regret (%)** | Regret relative to the faster measured cost | Makes comparison across differently scaled workloads more meaningful |
| **Graph selection rate (%)** | Fraction of cases where the system selected Graph | Shows how often Graph was used |
| **Actual Graph win rate (%)** | Fraction of cases where measured Graph E2E cost was lower | Shows how often Graph truly won |
| **Interval coverage (%)** | Fraction of observed values contained in the predicted intervals | Measures how well uncertainty intervals contain actual measurements |
| **Peak VRAM (MiB)** | Highest observed GPU memory use during a run | Helps understand memory requirements |
| **GPU utilization (%)** | Sampled proportion of GPU activity | Gives context about GPU workload |
| **Temperature (°C)** | GPU temperature during monitoring | Helps identify thermal conditions |
| **Power (W)** | GPU power draw reported by monitoring | Gives context about energy use |
| **Output validation** | Whether Normal and Graph outputs agree within configured tolerances | Checks numerical correctness |
| **Fallback count** | Number of cases where execution used a safe alternative or did not follow the initially preferred path | Helps identify compatibility or runtime issues |

### 11.1 Latency

Latency is the time required to complete an execution. It is usually measured in milliseconds.

Example: if a model takes 12 ms to process one batch, its latency for that batch is 12 ms.

### 11.2 Speedup

For a comparison of Normal CUDA against Graph end-to-end execution:

$$
\text{Speedup} =
\frac{\text{Normal CUDA time}}{\text{Graph E2E time}}
$$

Example: if Normal CUDA takes 100 ms and Graph E2E takes 20 ms:

$$
\text{Speedup} = \frac{100}{20}=5\times
$$

Graph is five times faster for that measured comparison.

### 11.3 Decision accuracy

$$
\text{Decision Accuracy} =
\frac{\text{Correct decisions}}{\text{Total decisions}}\times100
$$

A decision is correct when the selected mode matches the faster measured mode under the evaluation's comparison rule.

### 11.4 Regret

Regret is the extra execution time compared with choosing the faster measured alternative.

$$
\text{Regret} =
T_{\text{selected}}-T_{\text{best measured}}
$$

A regret of zero means the selected mode was the faster measured option (or tied under the evaluation rule). Larger regret means a greater performance penalty.

### 11.5 Normalized regret

$$
\text{Normalized Regret} =
\frac{T_{\text{selected}}-T_{\text{best measured}}}
{T_{\text{best measured}}}\times100
$$

This expresses the penalty as a percentage of the faster measured cost.

### 11.6 Interval coverage

$$
\text{Coverage} =
\frac{\text{Observed values inside the interval}}
{\text{Total observed values}}\times100
$$

If coverage is low, the uncertainty intervals are not containing enough actual observations. This is an important diagnostic, even if the decision engine still avoids harmful Graph choices in the evaluated cases.

---

## 12. Dashboard

The project includes a unified Streamlit application that combines live GPU execution with historical research analytics.

### Dashboard pages

| Page | Purpose |
|---|---|
| Overview | Displays project status and key information |
| Live Adaptive Execution | Runs supported workloads through the adaptive decision engine |
| Adaptive Decision Engine | Explains the decision, confidence, cost estimates, and safety checks |
| GPU Monitor | Displays local GPU and environment telemetry |
| Research Analytics | Explores held-out evaluation results and metrics |
| GPU Performance Comparison | Compares the RTX 2050 and RTX 5060 Ti research results |
| Model Inference Lab | Runs pretrained image-classification experiments or synthetic tensor workloads |

### Live execution versus historical evidence

The dashboard distinguishes between:

- **Live measurements:** Values collected from the GPU currently running the application.
- **Frozen research evidence:** Results from the completed, held-out evaluation experiments.

These are not interchangeable. A live run does not alter the frozen research profiles or historical evaluation results.

---

## 13. Model Inference Lab

The Model Inference Lab provides two experiment modes.

### 13.1 Pretrained image classification

The lab supports pretrained image-classification models such as:

- MobileNetV3-Small
- ResNet-18

A compatible pretrained checkpoint or supported pretrained weights are required for meaningful image predictions. Randomly initialized research models are not meaningful image classifiers.

The lab can compare Normal CUDA and CUDA Graph execution, validate outputs, and display timing information. These image-classification experiments are labelled experimental and do not modify the frozen adaptive calibration profiles.

### 13.2 Synthetic tensor workload testing

This mode runs synthetic MLP, CNN, and Transformer workloads to study execution performance. It can use adaptive selection or compare execution approaches, depending on the selected experiment settings.

Synthetic workloads are useful for studying GPU execution overhead. They do not measure real-world classification accuracy.

---

## 14. Project Structure

The following is a simplified view of the main project organization. Additional files and experiment artifacts are retained in the repository.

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
├── profiles/
│   ├── rtx2050/
│   └── rtx5060ti/
│
├── results/
│   └── v5/
│
├── artifacts/
│   └── v5/
│
├── benchmarks/
├── tests/
│   └── v5/
├── graphs/
│   └── v5/
│       └── cross_gpu/
├── reports/
└── README.md
```

---

## 15. Installation and Setup

### 15.1 Requirements

- Windows 10/11 or a compatible Linux environment
- NVIDIA GPU with a CUDA-capable driver
- Python version compatible with the installed PyTorch and project dependencies
- A compatible CUDA-enabled PyTorch installation
- Git

The tested environments used Python 3.14.7 and PyTorch 2.14.1+cu130 on the RTX 2050 system, and Python 3.12.10 and PyTorch 2.14.1+cu130 on the RTX 5060 Ti system. Your environment may require a different compatible Python/PyTorch combination.

### 15.2 Clone the repository

```bash
git clone https://github.com/4bhi10000/Reducing-AI-Inference-Overhead-with-CUDA-Graphs.git
cd Reducing-AI-Inference-Overhead-with-CUDA-Graphs
```

### 15.3 Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### 15.4 Install dependencies

Install the CUDA-enabled PyTorch build compatible with your driver and Python version, following the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

Then install the project's application dependencies:

```bash
pip install streamlit plotly pandas numpy pillow torchvision pyyaml
```

If the repository contains a maintained `requirements.txt`, prefer installing from it:

```bash
pip install -r requirements.txt
```

### 15.5 Verify the GPU

```bash
nvidia-smi
```

Verify PyTorch CUDA access:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not available')"
```

---

## 16. Running the Application

From the repository root, run:

```bash
streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit, usually:

```text
http://localhost:8501
```

Keep the terminal open while using the dashboard. Stop the application with `Ctrl+C`.

### Running the tests

Run the CPU-only dashboard and engine tests:

```bash
pytest tests/test_v5_dashboard.py tests/test_model_inference_lab.py tests/v5 -q
```

To run tests without exposing a GPU to the test process, use an environment with CUDA visibility disabled. For example, in PowerShell:

```powershell
$env:CUDA_VISIBLE_DEVICES=""
pytest tests/test_v5_dashboard.py tests/test_model_inference_lab.py tests/v5 -q
```

GPU benchmarks should be run only when the appropriate hardware and environment are available. Do not run benchmark scripts merely to view the historical research results.

---

## 17. Limitations

The following limitations should be considered when interpreting the project.

1. **Finite evaluation set:** Each GPU's held-out evaluation contains 36 configurations. Results do not prove behaviour for every possible workload or GPU.
2. **Coverage below target:** The observed Normal CUDA interval coverage was below 90% on both GPUs. The intended coverage level must not be presented as achieved.
3. **Hardware specificity:** Calibration profiles are specific to their target hardware and software environment. A profile from another GPU is not automatically eligible for HIGH confidence.
4. **Conservative decisions:** The safe fallback can miss cases where CUDA Graph would have been faster.
5. **Synthetic workloads:** MLP, CNN, and Transformer benchmark workloads help study execution behaviour, but they do not represent every production inference workload.
6. **Runtime compatibility:** CUDA Graph capture requires compatible operations, stable execution behaviour, and correct warmup/setup. Some workloads may not be graph-capturable.
7. **Live versus historical results:** Live dashboard runs may differ from frozen research measurements due to temperature, power state, background activity, software versions, and runtime conditions.
8. **Image-classification scope:** Meaningful image predictions require valid pretrained weights. Synthetic benchmark models are not substitutes for pretrained classifiers.

---

## 18. Team Members

Developed as an academic project by:

| Name | Role |
|---|---|
| Abhijit R H | Project team member |
| Sagar P M | Project team member |
| Chaitra V | Project team member |
| Ishani Goudar | Project team member |

**Institution:** KLE Technological University, BVB Campus, Hubballi, Karnataka  
**Branch:** Computer Science and Artificial Intelligence (CSAI)

---

## 19. Conclusion

This project demonstrates that CUDA Graph replay is not automatically the best choice for every AI inference workload. Its benefit depends on workload characteristics, batch size, expected repetitions, graph capture cost, hardware, and the reliability of performance predictions.

The developed framework compares total execution costs, incorporates uncertainty intervals, applies a safety margin, and uses Normal CUDA as a fallback when confidence is insufficient. It was evaluated on an NVIDIA RTX 2050 and an NVIDIA RTX 5060 Ti using separate hardware-specific calibration profiles.

The held-out evaluations recorded **zero harmful Graph selections** on both GPUs, while also revealing conservative decisions and imperfect interval coverage. These findings show both the value and the remaining challenges of confidence-aware adaptive execution.

The unified dashboard makes the system easier to inspect by combining live execution, decision explanations, GPU monitoring, and historical research analytics in one application.

**The central takeaway:** the fastest execution method should be selected using measured evidence and the total expected cost—not by assuming that CUDA Graphs are always faster.

---

## References and Further Reading

- [NVIDIA CUDA Graphs Documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [PyTorch CUDA Graphs Documentation](https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)
- [PyTorch Documentation](https://pytorch.org/docs/stable/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

<div align="center">

**Confidence-Aware, Hardware-Specific Adaptive CUDA Execution**

*KLE Technological University · CSAI*

</div>
