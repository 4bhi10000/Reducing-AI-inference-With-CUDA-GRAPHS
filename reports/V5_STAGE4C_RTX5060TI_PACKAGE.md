# V5 Stage 4C-5 — RTX 5060 Ti Final Evidence Package Report

**Status:** **`COMPLETE & VERIFIED`** *(with 2 non-fabricated missing scratch scripts documented)*  
**Unpacked Package Directory:** `artifacts/v5/rtx5060ti/`  
**Final ZIP Archive:** `artifacts/v5/rtx5060ti/V5_RTX5060TI_EVIDENCE_PACKAGE.zip`  
**ZIP Size:** `3,541,928 bytes` (`3.38 MiB`)  
**ZIP SHA-256:** `99F6FE2D5BD19D17BE5D52C3B00C9E69D77D24C15E61332E7729C2838A060F65`  

---

## 1. Hardware & Software Environment

- **GPU:** `NVIDIA GeForce RTX 5060 Ti` (`CC 12.0`, `16,311 MiB` VRAM)
- **Driver / Runtime:** NVIDIA Driver `610.88`, CUDA Runtime `13.0`, PyTorch `2.14.1+cu130`, Python `3.12.10`, Windows 11

---

## 2. Dataset Sizes & Frozen Profile

- **Calibration (`exact_per_batch`):** `405` configurations, `2,835` raw trials, `36 / 36` residual distributions (`N_MIN = 30`), `0` `D_eval` leakage.
- **Held-Out `D_eval`:** `36` configurations, `252` raw trials, `9 / 9` eager-vs-Graph output validations (`max_abs_diff = 0.0`), `0` failures/OOMs/fallbacks.
- **Frozen Profile SHA-256:** `22280D5B800A9701532285C35BCDDC633D9F11CEC44D3E23E36A2D243132DDB5`
- **Evaluation Headline Results:** `66.67%` accuracy (`24 / 36`), `0` harmful Graph selections, `12` conservative Normal selections, `217.3509 ms` total regret, `79.17%` `HIGH` Normal / `100.0%` `HIGH` Graph E2E / `79.17%` `HIGH` Joint coverage.
- **Analysis Outputs:** `15 / 15` non-empty PNG visualizations + `V5_STAGE4C_RTX5060TI_ANALYSIS.md`.

---

## 3. Package Completeness & Integrity Verification

| Check | Result |
|---|---|
| Files Copied from Original Sources | **46 / 46 PASS** (every copied SHA-256 matches original byte-for-byte) |
| Package Manifest (`manifests/package_sha256_manifest.txt`) | **48 / 48 PASS** (`46` copied + `README.md` + `missing_artifacts.json`) |
| ZIP Archive Verification | **49 / 49 PASS** (`48` manifest entries + `package_sha256_manifest.txt`, `0` mismatches) |
| Original Calibration Manifest | **6 / 6 PASS** |
| Original Evaluation Manifest | **8 / 8 PASS** |
| Original Profile Manifest | **4 / 4 PASS** |
| RTX 2050 Package Untouched | **49 / 49 PASS** |
| Cross-GPU Package Untouched | **17 / 17 PASS** |
| Historical A/B/C Baseline Untouched | **108 / 108 PASS** |

---

## 4. Missing Files & Limitations (Explicitly Recorded, Not Fabricated)

1. `scratch/generate_stage4c4_analysis.py` — Stage 4C-4 graph-generation script executed on the college PC; not present in the synced workspace.
2. `scratch/run_stage4c3_deval.py` — Stage 4C-3 evaluation runner executed on the college PC; not present in the synced workspace.

All data outputs, manifests, frozen profiles, 15 PNGs, and Stage 4B/4C reports are complete and verified.
