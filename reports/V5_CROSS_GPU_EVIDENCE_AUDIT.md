# Stage 5 — V5 Cross-GPU Evidence Integrity Audit

**Audit Date:** 2026-12-20  
**Mode:** Read-Only Verification (zero benchmarks run, zero files modified, zero missing evidence fabricated)  

---

## 1. Evidence Package Locations

| GPU | Package / Artifact Location | Consolidated ZIP / Bundle |
|---|---|---|
| **RTX 2050 (4 GB)** | `artifacts/v5/rtx2050/` (`calibration/`, `evaluation/`, `profile/`, `analysis/`, `reports/`, `manifests/`) | `artifacts/v5/rtx2050/V5_RTX2050_EVIDENCE_PACKAGE.zip` |
| **RTX 5060 Ti (16 GB)** | Distributed across `results/v5/rtx5060ti/`, `profiles/rtx5060ti/`, `graphs/v5/rtx5060ti/`, `reports/V5_STAGE4C_RTX5060TI_*.md` | **None** (`artifacts/v5/rtx5060ti/` does not exist) |

---

## 2. Manifest & Frozen Profile Checksum Verification

| Check | RTX 2050 | RTX 5060 Ti | Status |
|---|---|---|---|
| Frozen Profile SHA-256 | `EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3` | `22280D5B800A9701532285C35BCDDC633D9F11CEC44D3E23E36A2D243132DDB5` | **PASS (both)** |
| Package Manifest | `49 / 49` entries match | N/A (no consolidated package) | **PASS (2050)** |
| Calibration Manifest | `9 / 9` entries match | `6 / 6` entries match | **PASS (both)** |
| Evaluation Manifest | `7 / 7` entries match | `8 / 8` entries match | **PASS (both)** |
| Profile Checksum File | `v5_calibration_v2.sha256.txt` verified | `4 / 4` entries in `v5_calibration_v2.sha256.txt` match | **PASS (both)** |

---

## 3. Matrix, Disjointness & Consistency Verification

| Property | RTX 2050 | RTX 5060 Ti | Status |
|---|---|---|---|
| Calibration Configurations (`D_fit`+`D_res`+`D_eval`) | `405` (`2,835` trials) | `405` (`2,835` trials) | **EXACT MATCH** |
| Residual Distributions (`12` groups × `3` components) | `36 / 36` (`N_MIN = 30`) | `36 / 36` (`N_MIN = 30`) | **EXACT MATCH** |
| `D_eval` Leakage into `D_res` | `0` overlaps | `0` overlaps | **PASS** |
| Held-Out `D_eval` Configurations | `36` (`252` trials) | `36` (`252` trials) | **EXACT MATCH** |
| Held-Out Matrix Parity | `3` archs × `{4, 32, 128}` × `{1, 10, 100, 1000}` | Identical `36` `(variant, B, N)` tuples | **EXACT MATCH** |
| Eager-vs-Graph Output Validation | `9 / 9` passed (`max_abs_diff = 0.0`) | `9 / 9` passed (`max_abs_diff = 0.0`) | **PASS** |
| Runtime Failures / OOMs / Fallbacks | `0` | `0` | **PASS** |
| Stage 4C-4 Analysis Report & Graphs | `V5_STAGE4C_RTX2050_ANALYSIS.md` + `15 / 15` PNGs | `V5_STAGE4C_RTX5060TI_ANALYSIS.md` + `15 / 15` PNGs | **PASS** |
| Evaluation Report vs Raw CSV Consistency | `72.22%` (`26/36`), `1309.8393 ms` regret — matches raw CSV | `66.67%` (`24/36`), `217.3509 ms` regret — matches raw CSV | **PASS** |

---

## 4. Missing Evidence / Packaging Limitations (Reported Without Modification)

1. **No Consolidated RTX 5060 Ti Evidence Package:** Unlike RTX 2050 (`artifacts/v5/rtx2050/`), the RTX 5060 Ti workspace does not have an `artifacts/v5/rtx5060ti/` bundle or ZIP archive; its files are distributed across `results/v5/rtx5060ti/`, `profiles/rtx5060ti/`, `graphs/v5/rtx5060ti/`, and `reports/`.
2. **Missing RTX 5060 Ti Analysis Script:** The RTX 5060 Ti Stage 4C-4 graph-generation script (`scratch/generate_stage4c4_analysis.py` on the college PC) is not present in the synced repository. All 15 RTX 5060 Ti PNGs and `evaluation_summary.json` / `v5_deval_results.csv` are present and verified.
3. **Pre-Sync Calibration Layout Difference:** As documented in `V5_RTX2050_POST_CALIBRATION_COMPATIBILITY.md`, RTX 2050's calibration directory lacks `validation/eager_vs_graph_validation.json` from `D_fit`, but its `evaluation/validation_evidence.json` provides complete `9 / 9` eager-vs-Graph output equivalence proof for all `D_eval` `(variant, batch)` pairs.

---

## 5. Audit Conclusion

Both GPUs' frozen profiles, calibration datasets, and held-out `D_eval` raw evaluation records are **verified, intact, disjoint, and directly comparable** under normalized, hardware-independent metrics.
