# Final Acceptance Audit — Adaptive CUDA Dashboard

**Application:** Confidence-Aware, Hardware-Specific Adaptive CUDA Execution (*Adaptive CUDA Dashboard*)  
**Audit Status:** **PASSED**  
**URL Tested:** `http://localhost:8501` (Desktop `1440×900`)

---

## 1. Executive Summary

The complete 7-page Adaptive CUDA Dashboard (including the integrated **Model Inference Lab**) passed all functional, security, persistence, research-integrity, and Light/Dark Mode UI checks:

- **Light Mode (Default) & Dark Mode Toggle:** Implemented in `.streamlit/config.toml`, `dashboard/config.py`, `dashboard/components/sidebar.py`, `dashboard/app.py`, and shared `style_plotly()` helper. Verified in browser at `1440×900` across all 7 pages with persistence across reruns and navigation.
- **Image Classification (3 Real Images × 2 Models):** Verified `mobilenet_v3_small` and `resnet18` with official `torchvision` ImageNet-1K pretrained weights (`DEFAULT` weights) on `dog_samoyed.jpg`, `cat_tabby.jpg`, and `sports_car.jpg`, plus corrupt image rejection.
- **CUDA Graph Benchmark Methodology:** Verified symmetric `NormalCUDAExecutor.run_n` vs `CUDAGraphExecutor.replay_n` timing, warmup before capture, `torch.cuda.synchronize()`, capture/setup cost inclusion in `Graph E2E`, eager-vs-graph numerical equivalence, and failed-capture safety.
- **Checkpoint Security:** Verified all 5 security test cases (valid compatible, invalid extension, wrong architecture, oversized `>250 MiB`, malformed/corrupt) with safe loading (`weights_only=True` when supported, no arbitrary code execution).
- **Experiment History Persistence:** Verified persistent CSV storage in `results/v5/dashboard_runs/dashboard_runs_index.csv` (26 recorded runs across `image_classification` and `live_execution`), preserved across restarts with working mode/status filters and failed-run exclusion from success metrics.
- **Research Integrity:** Confirmed frozen RTX 2050 and RTX 5060 Ti profiles and historical A/B/C / `D_fit` / `D_res` / `D_eval` artifacts remain byte-for-byte unchanged.

---

## 2. Light Mode & Dark Mode UI Audit (1440×900)

### 2.1 Theme Architecture
- **Default Theme:** `Light Mode` configured in `.streamlit/config.toml` (`base = "light"`, `#F8FAFC` background, `#F1F5F9` sidebar, `#0F172A` text, `#0284C7` accent) and `THEMES["Light Mode"]` in `dashboard/config.py`.
- **Theme Switcher:** Sidebar `Theme` radio (`Light Mode` / `Dark Mode`) stored in `st.session_state["theme_mode"]` and preserved across reruns and page transitions.
- **Plotly Charts:** Shared `style_plotly(fig, theme_mode)` in `dashboard/config.py` applies consistent `plotly_white` / `plotly_dark` templates, backgrounds, gridlines, font colors, title colors, axis tick/title colors, legend item colors, legend title colors, and facet annotations.

### 2.2 Issues Found & Fixed During Visual Audit
1. **Dark Mode Alert Banners (`st.info` / `st.success`):** Streamlit's inner `[data-testid="stAlertContainer"]` / `[data-baseweb="notification"]` retained bright pastel backgrounds with light text in Dark Mode. Fixed in `_inject_theme_css()` (`dashboard/app.py`) by styling `[data-testid="stAlert"] > div`, `[data-testid="stAlertContainer"]`, and `[data-baseweb="notification"]` with `t["card"]` (`#172033`) and `t["border"]` (`#334155`).
2. **Dark Mode Plotly Legend Titles:** Legend titles (`variable`, `Outcome`, `GPU`) rendered in dark text against `#172033`. Fixed in `style_plotly()` by explicitly setting `legend={"font": {"color": font_color}, "title": {"font": {"color": font_color}}}`.
3. **Overview Metric Card Wrapping/Clipping:** Tightened `[data-testid="stMetric"]` padding (`10px 12px`), `[data-testid="stMetricValue"]` font size (`0.98rem`), `word-break: normal; overflow-wrap: break-word;`, and `.block-container { max-width: 100% !important; }`.
4. **Model Inference Lab Tab Overflow:** Shortened tab labels to `"Image Classification"` and `"Synthetic Tensor Lab"` so both fit cleanly on one line without horizontal scroll arrows.
5. **Re-verification Result:** Re-verified at `1440×900` in both Light Mode and Dark Mode — all 7 pages, metric cards, alert banners, file uploaders, selectboxes, and Plotly charts passed.

---

## 3. Pretrained Image Classification Validation

Tested on NVIDIA GeForce RTX 2050 with `Compare Both`, `N=20`, `warmup=10`, `trials=3`:

| Model | Image | Top-1 Prediction | Confidence | Normal CUDA (ms) | Capture (ms) | Graph E2E (ms) | Speedup | Output Valid |
|---|---|---|---|---:|---:|---:|---:|---|
| `mobilenet_v3_small` | `dog_samoyed.jpg` | Samoyed | 75.79% | 384.80 | 20.06 | 43.91 | 8.76x | `True` |
| `mobilenet_v3_small` | `cat_tabby.jpg` | Egyptian cat | 37.76% | 357.38 | 16.89 | 49.05 | 7.29x | `True` |
| `mobilenet_v3_small` | `sports_car.jpg` | sports car | 74.61% | 347.97 | 15.34 | 43.19 | 8.06x | `True` |
| `resnet18` | `dog_samoyed.jpg` | Samoyed | 88.47% | 172.49 | 11.01 | 69.01 | 2.50x | `True` |
| `resnet18` | `cat_tabby.jpg` | Egyptian cat | 46.52% | 160.39 | 12.89 | 69.81 | 2.30x | `True` |
| `resnet18` | `sports_car.jpg` | sports car | 77.98% | 161.55 | 11.90 | 69.65 | 2.32x | `True` |

- **Preprocessing & Weights:** Uses official `torchvision` `weights.transforms()` normalization and `IMAGENET1K_V1` / `DEFAULT` weights; random weights are never presented as pretrained.
- **Corrupt / Failed Image Upload:** Verified corrupt image bytes raise a clear, user-visible error (`UnidentifiedImageError: cannot identify image file`).

---

## 4. CUDA Graph Benchmark Methodology & MobileNetV3-Small Investigation

### 4.1 Timing Methodology Verification
- **Equivalent Inputs & Warmup:** Both Normal CUDA and CUDA Graph paths receive identical preprocessed tensors (`(1, 3, 224, 224)` for image models; `input_factory` tensors for synthetic workloads). Warmup (`warmup=10` in lab / `50` in calibrated runs) runs prior to CUDA Graph capture.
- **Synchronization & Capture Inclusion:** `torch.cuda.synchronize()` guards timing boundaries. `Graph E2E` includes `Capture/Setup` + `N × Replay` (`C_setup + N * L_graph`), directly comparable against `Normal CUDA` (`N * L_normal`).
- **Equivalence & Failure Safety:** Eager vs Graph outputs are compared numerically (`validation_passed`), and failed captures surface structured `ERROR` states without reporting misleading speedups.

### 4.2 Why `MobileNetV3-Small` Normal CUDA (`387.159 ms`) Is Higher Than Graph E2E (`49.505 ms`)
- **Root Cause:** Although `MobileNetV3-Small` has fewer FLOPs than `ResNet-18`, its architecture uses many small sequential kernels (depthwise-separable convolutions, Squeeze-and-Excitation blocks, and Hardswish activations).
- **Eager Dispatch Bottleneck:** Under Normal CUDA execution across `N=20` iterations, Python/PyTorch CPU kernel-launch overhead dominates GPU compute (`~17.4–19.4 ms` per image, `348–387 ms` total for `N=20`), whereas `ResNet-18` launches fewer, larger kernels (`160–172 ms` total).
- **CUDA Graph Amortization:** CUDA Graph captures the entire kernel DAG once (`15.3–25.2 ms`) and replays it on the GPU with minimal CPU launch overhead (`~1.1–1.6 ms` per image), yielding `43.2–49.5 ms` E2E (`7.29x–8.76x` speedup) using symmetric timing methodology.

---

## 5. Checkpoint Security Verification

Verified via automated tests in `tests/test_model_inference_lab.py`:

1. **Valid Compatible Checkpoint:** `.pt`/`.pth` matching target architecture loads cleanly and reports `checkpoint_loaded=True`.
2. **Invalid Extension:** Non-`.pt`/`.pth`/`.ckpt` files are rejected before deserialization.
3. **Wrong Architecture Checkpoint:** Loading a `mobilenet_v3_small` state dict into `resnet18` is rejected with a clear architecture/shape mismatch error.
4. **Oversized Checkpoint (`>250 MiB`):** Rejected safely on size check before `torch.load`.
5. **Malformed / Corrupt Checkpoint:** Corrupt binary payloads are caught cleanly with descriptive errors without executing arbitrary Python code.

---

## 6. Experiment History Persistence

- **Storage:** `dashboard/services/result_service.py` persists completed runs to `results/v5/dashboard_runs/dashboard_runs_index.csv` and per-run JSON records under `results/v5/dashboard_runs/`.
- **Verified State:** `26` persisted rows covering `image_classification` and `live_execution`, surviving dashboard restarts and filterable by mode and status. Failed runs are never recorded as successful.

---

## 7. Research Integrity Verification

- **RTX 2050 Frozen Profile (`profiles/rtx2050/v5_calibration_v2.json`):** SHA-256 `EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3` — **UNCHANGED**.
- **RTX 5060 Ti Frozen Profile (`profiles/rtx5060ti/v5_calibration_v2.json`):** SHA-256 `22280D5B800A9701532285C35BCDDC633D9F11CEC44D3E23E36A2D243132DDB5` — **UNCHANGED**.
- **Isolation:** Live Model Inference Lab runs (both Pretrained Image Classification and Synthetic Tensor Lab) are explicitly labeled experimental/uncalibrated where applicable and never modify frozen calibration profiles, `D_fit`/`D_res`/`D_eval` datasets, or historical A/B/C research analytics.

---

## 8. Automated Test Results

Executed with `CUDA_VISIBLE_DEVICES=""` after final CSS/Plotly edits:

- `pytest tests/test_model_inference_lab.py tests/test_v5_dashboard.py -q`: **15 passed**
- `pytest tests/v5 -q`: **79 passed**
