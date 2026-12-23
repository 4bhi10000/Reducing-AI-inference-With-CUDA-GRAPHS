# V5 Stage 4C — RTX 2050 Pre-Execution Preflight Report

**Preflight Verdict:** **`ALL CHECKS PASSED — CLEARED FOR FULL CALIBRATION`**

## 1. Live Environment Verification
- **GPU:** `NVIDIA GeForce RTX 2050` (`4096 MiB` total, `2936 MiB` free, `1029 MiB` used by Windows/desktop, `54 °C`, Driver `581.29`, CC `8.6`)
- **Software:** Python `3.14.7`, PyTorch `2.14.1+cu130`, CUDA Runtime `13.0`, `cuda_available=True`
- Matches `reports/V5_STAGE4B_RTX2050_ENVIRONMENT.md`.

## 2. Pre-Execution Validation Checklist
- [x] **Collector CLI `--help`:** Verified (`--mode {exact_per_batch,pooled_interp}`, `--dry-run`, `--out-dir`).
- [x] **CPU-only V5 Test Suite (`python -m pytest tests/v5 -v`):** **68 passed, 0 failed** (`7.28 s`).
- [x] **Collector `--dry-run` (`exact_per_batch`):** `DRY_RUN_VALIDATED` — `405` configs, `2,835` expected trials, `405` unique `observation_ids`.
- [x] **Partition Counts:** `D_fit = 9`, `D_res = 360` (`12` groups × `30`), `D_eval = 36` (archived raw only, `0` calibration use).
- [x] **Three Measurement Components:** `normal_per_replay`, `graph_per_replay`, `graph_capture_setup` independently recorded.
- [x] **Memory Safety Estimates (`B=64, 128`):** `mlp_baseline` (`4.0–5.0 MiB`), `cnn_baseline` (`6.4–12.4 MiB`), `transformer_baseline` (`1.8–2.0 MiB`) — well under `2,936 MiB` free VRAM.
- [x] **Historical Integrity:** `108 / 108` historical files unchanged (`changed=0, missing=0`).
