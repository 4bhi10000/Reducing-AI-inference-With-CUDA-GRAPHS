# V5 RTX 2050 Evidence Package

Complete, self-contained, SHA-256 verified evidence package for the **RTX 2050 (4 GB VRAM)** V5 confidence-aware adaptive CUDA execution experiment (`Stages 4C-1 through 4C-4`).

## Experiment Summary
- **Hardware:** NVIDIA GeForce RTX 2050 (`CC 8.6`, `4096 MiB` VRAM), Driver `581.29`, CUDA `13.0`, PyTorch `2.14.1+cu130`, Python `3.14.7`.
- **Calibration (`exact_per_batch`):** `405` configurations (`2,835` raw trials), `36 / 36` residual distributions meeting `N_MIN = 30`, `0` skipped/OOMs.
- **Frozen Profile:** `profile/v5_calibration_v2.json` (`SHA-256: EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3`).
- **Held-Out `D_eval`:** `36` configurations (`252` raw trials), `72.22%` accuracy (`26 / 36`), `0` harmful Graph selections, `10` conservative Normal selections, `1309.8393 ms` total regret, `27.78%` Normal / `63.89%` Graph E2E / `27.78%` Joint interval coverage.

## Directory Organization
- `calibration/`: Raw calibration trials, residual observations, telemetry, status, fingerprint, and calibration manifest.
- `evaluation/`: Held-out `D_eval` raw trials, results, locked pre-timing decisions, summary, output equivalence validation evidence, failures, telemetry, and evaluation manifest.
- `profile/`: Read-only frozen V5 profile, checksum file, and Stage 4C-2 profile freeze report.
- `analysis/`: All 15 PNG visualizations (`analysis/graphs/`), Stage 4C-4 analysis report, and graph-generation script.
- `reports/`: All Stage 4C RTX 2050 reports (preflight, post-update audit, compatibility audit, calibration, profile freeze, evaluation, analysis).
- `manifests/`: Package SHA-256 manifest, original calibration & evaluation manifests, and historical integrity verification record.
