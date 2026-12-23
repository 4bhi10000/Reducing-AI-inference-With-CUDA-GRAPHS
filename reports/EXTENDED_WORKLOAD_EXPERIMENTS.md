# Extended Workload Generalization Experiments (RTX 2050, 4 GB VRAM)

**Hardware & Software:** NVIDIA GeForce RTX 2050 (4 GB VRAM), Python 3.14.7, PyTorch 2.14.1+cu130, CUDA 13.0 (Windows).  
**Preservation Guarantee:** All V1–V4.1, original MLP baseline, and prior generalized results (`GENERALIZED_FRAMEWORK_VALIDATION.md`) are untouched.

---

## 1. Experiment Design & Generalization Regimes
To evaluate whether `ProfileBasedGeneralizingSelector` can make reliable decisions **without** using measured benchmark results of the configuration being predicted, we evaluated **156 configurations** (0 OOM/skipped) across three strictly separated groups:

1. **Group A (`previously_calibrated`, 36 configs):** Baseline architectures (`mlp_baseline`, `cnn_baseline`, `transformer_baseline`) at anchor batches `[1, 16, 64]` × `N ∈ [1, 10, 100, 1000]`.
2. **Group B (`unseen_config_known_arch`, 36 configs):** Same baseline architectures at **held-out batch sizes `[4, 32, 128]`**, predicted solely from Group A anchor calibrations via interpolation/extrapolation.
3. **Group C (`new_architecture_in_family`, 84 configs):** **7 new architectures** (`mlp_deep`, `mlp_wide`, `cnn_deep_channels`, `cnn_highres`, `transformer_short_seq`, `transformer_long_seq`, `transformer_wide`) at `[1, 16, 64]`, predicted **zero-shot** from the family baseline anchors.

---

## 2. Results Summary (`extended_generalization_summary.csv`)

| Evaluation Group | Family | Configs | Correct | Accuracy | Conservative Misses | Harmful Misses | Mean Actual Speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| **Group A: Previously Calibrated** | MLP | 12 | 12 | **100.0%** | 0 | **0** | 4.25x |
| **Group A: Previously Calibrated** | CNN | 12 | 9 | 75.0% | 3 | **0** | 3.70x |
| **Group A: Previously Calibrated** | Transformer | 12 | 11 | 91.7% | 1 | **0** | 2.90x |
| **Group B: Unseen Configs (Known Arch)** | MLP | 12 | 12 | **100.0%** | 0 | **0** | 3.54x |
| **Group B: Unseen Configs (Known Arch)** | CNN | 12 | 12 | **100.0%** | 0 | **0** | 2.36x |
| **Group B: Unseen Configs (Known Arch)** | Transformer | 12 | 11 | 91.7% | 1 | **0** | 2.51x |
| **Group C: New Architecture (Zero-Shot)** | MLP | 24 | 24 | **100.0%** | 0 | **0** | 3.34x |
| **Group C: New Architecture (Zero-Shot)** | CNN | 24 | 18 | 75.0% | 0 | **6** | 2.61x |
| **Group C: New Architecture (Zero-Shot)** | Transformer | 36 | 29 | 80.6% | 0 | **7** | 3.15x |

---

## 3. Key Scientific Findings
1. **Held-out batch sizes generalize reliably (Group B: 35/36 = 97.2%, 0 harmful misses):**
   Interpolating/extrapolating `L_normal(B)`, `L_graph(B)`, and `C_setup(B)` from `[1, 16, 64]` anchors accurately predicts unseen batch sizes `[4, 32, 128]` with **zero harmful mispredictions**.
2. **Zero-shot cross-architecture transfer succeeds on launch-bound MLPs (24/24 = 100%) but fails on compute-bound CNN/Transformer variants (13 harmful misses):**
   - All 13 harmful misses occurred on compute-heavier variants (`cnn_deep_channels`, `cnn_highres`, `transformer_long_seq`, `transformer_wide`) at `B ∈ {16, 64}`, where actual CUDA Graph speedup was `0.81x–0.995x`.
   - **Root cause:** The zero-shot scaling rule assumed the baseline's host-launch saving (`normals[0] - graphs[0]`) remains an invariant additive gap. When resolution, channels, sequence length, or `d_model` increases, GPU compute time grows and hides host launch overhead, eliminating CUDA Graph gains.
   - **Uncertainty signaling worked:** All 13 misses were flagged `confidence = "uncertain_unseen_arch"`, showing that `uncertain_unseen_arch` should trigger either a lightweight calibration probe on the new architecture or conservative `Normal CUDA` fallback.

---

## 4. Failed / Skipped Configurations & Limitations
- **OOM / Skipped Configurations:** **0** (`extended_skipped_configs.csv` is empty; all 156 configurations fit within RTX 2050 4 GB VRAM).
- **Limitations:**
  - Synthetic inputs only; no real dataset I/O or H2D transfer overhead.
  - Zero-shot cross-architecture transfer without at least one probe on the new architecture risks optimistic graph predictions on compute-bound CNN/Transformer variants.
  - Single-GPU hardware scope (RTX 2050 4 GB).

## 5. Generated Artifacts
- **CSVs (`results/extended_workloads/`):** `extended_mlp_results.csv`, `extended_cnn_results.csv`, `extended_transformer_results.csv`, `extended_generalization_summary.csv`, `extended_skipped_configs.csv`, `extended_config.json`.
- **Graphs (`graphs/extended_workloads/`):** `generalization_accuracy_by_group.png`, `family_speedup_diversity.png`.
