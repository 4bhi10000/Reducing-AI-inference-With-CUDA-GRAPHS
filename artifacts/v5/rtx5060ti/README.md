# V5 RTX 5060 Ti Evidence Package

Consolidated, SHA-256 verified evidence package for the **NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)** V5 confidence-aware adaptive CUDA execution experiment (`Stages 4B through 4C-4`).

## Experiment Summary
- **Hardware:** NVIDIA GeForce RTX 5060 Ti (`CC 12.0`, `16,311 MiB` VRAM), Driver `610.88`, CUDA `13.0`, PyTorch `2.14.1+cu130`, Python `3.12.10`.
- **Calibration (`exact_per_batch`):** `405` configurations (`2,835` raw trials), `36 / 36` residual distributions meeting `N_MIN = 30`, `0` skipped/OOMs.
- **Frozen Profile:** `profile/v5_calibration_v2.json` (`SHA-256: 22280D5B800A9701532285C35BCDDC633D9F11CEC44D3E23E36A2D243132DDB5`).
- **Held-Out `D_eval`:** `36` configurations (`252` raw trials), `66.67%` accuracy (`24 / 36`), `0` harmful Graph selections, `12` conservative Normal selections, `217.3509 ms` total regret, `79.17%` HIGH Normal / `100.0%` HIGH Graph E2E / `79.17%` HIGH Joint coverage.

## Known Missing Source Scripts (Not Fabricated)
- `scratch/generate_stage4c4_analysis.py` (college PC Stage 4C-4 graph script not synced)
- `scratch/run_stage4c3_deval.py` (college PC Stage 4C-3 evaluation runner not synced)

## Directory Organization
- `calibration/`: Raw calibration trials, `D_res` residuals, 1 Hz telemetry, eager-vs-Graph validation, status, fingerprint, and calibration manifest.
- `evaluation/`: Held-out `D_eval` manifest, raw trials, results, locked decisions, summary, validation evidence, failures, telemetry, and evaluation manifest.
- `profile/`: Read-only frozen V5 profile, checksum manifest, and Stage 4C-2 profile freeze report.
- `analysis/`: All 15 PNG visualizations (`analysis/graphs/`) and Stage 4C-4 analysis report.
- `reports/`: All Stage 4B/4C RTX 5060 Ti reports.
- `manifests/`: Package SHA-256 manifest, original calibration/evaluation/profile manifests, and `missing_artifacts.json`.
