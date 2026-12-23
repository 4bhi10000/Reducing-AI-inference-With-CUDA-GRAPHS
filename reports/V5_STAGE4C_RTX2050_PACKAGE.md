# V5 Stage 4C-5 — RTX 2050 Final Evidence Package Report

**Status:** **`COMPLETE & VERIFIED`**  
**Unpacked Package Directory:** `artifacts/v5/rtx2050/`  
**Final ZIP Archive:** `artifacts/v5/rtx2050/V5_RTX2050_EVIDENCE_PACKAGE.zip`  
**ZIP Size:** `1,194,284 bytes` (`1.14 MiB`)  
**ZIP SHA-256:** `25D416AC4F65EBEB629EC62AD58B37778728A7BC59A9082361D3831EA9EADE24`  

---

## 1. Package Completeness & Integrity Summary

| Check | Result | Details |
|---|---|---|
| Copied Source Artifacts | **47 / 47 PASS** | All copied SHA-256 hashes match original sources byte-for-byte |
| Package Manifest (`manifests/package_sha256_manifest.txt`) | **49 / 49 PASS** | 47 copied files + `README.md` + `historical_integrity_verification.json` |
| ZIP Archive Verification | **50 / 50 PASS** | 49 manifest entries + `manifests/package_sha256_manifest.txt`, `0` mismatches |
| Missing Mandatory Files | **0** | None missing |
| Calibration Matrix Verified | **405 / 405 configs** | `2,835` raw trials, `36/36` residual distributions (`N_MIN=30`), `0` skipped |
| Held-Out `D_eval` Verified | **36 / 36 configs** | `252` raw trials, `9/9` output validation pairs, `0` failures |
| Frozen Profile SHA-256 | **PASS** | `EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3` |
| `D_eval` Leakage Check | **0 overlaps** | Verified against `partition_manifest.csv` |
| Historical & RTX 5060 Ti Integrity | **PASS** | `108 / 108` historical baseline files + `18 / 18` RTX 5060 Ti entries unchanged |

---

## 2. Complete File Inventory (`artifacts/v5/rtx2050/`)

### 2.1 `calibration/` (10 files)
- `calibration/raw/v5_raw_trials.csv` (`580,832 B`, `AE9E219DE22F...`) — 2,835 raw calibration trials
- `calibration/residuals/v5_observations.csv` (`69,744 B`, `73E9B75F08BE...`) — 405 observation summaries
- `calibration/telemetry/v5_telemetry_1hz.csv` (`200,088 B`, `ECAA1620C490...`) — 1,332 1 Hz GPU telemetry samples
- `calibration/validation/v5_skipped_configs.csv` (`68 B`, `463D0D07DFD4...`) — 0 skipped configs
- `calibration/manifests/partition_manifest.csv` (`39,244 B`, `19C35C237B1A...`) — 405 partition assignments
- `calibration/logs/v5_calibration.log` (`1,909 B`, `244F91520BCF...`)
- `calibration/status.json` (`198 B`, `6B3078334C89...`) — `COMPLETE`
- `calibration/environment_fingerprint.json` (`286 B`, `700D3028877D...`)
- `calibration/v5_calibration_v2.json` (`130,090 B`, `EE26800B6119...`)
- `calibration/sha256_manifest.txt` (`841 B`, `EA10DE152A41...`)

### 2.2 `evaluation/` (8 files)
- `evaluation/v5_deval_raw_trials.csv` (`52,834 B`, `ECC96F16F707...`) — 252 raw `D_eval` trials
- `evaluation/v5_deval_results.csv` (`16,237 B`, `E18357459BCE...`) — 36 per-config evaluation results
- `evaluation/v5_deval_decisions_locked.json` (`155,183 B`, `9708E19D80D8...`) — 36 pre-timing locked decisions
- `evaluation/evaluation_summary.json` (`11,868 B`, `9B381C298680...`)
- `evaluation/validation_evidence.json` (`4,245 B`, `8BD6CB3311AE...`) — 9/9 eager-vs-Graph checks
- `evaluation/failures.json` (`2 B`, `4F53CDA18C2B...`) — `[]`
- `evaluation/gpu_telemetry_1hz.csv` (`25,575 B`, `34C2B0813EC7...`) — 282 1 Hz samples
- `evaluation/sha256_manifest.txt` (`630 B`, `0F959F9AEDBE...`)

### 2.3 `profile/` (3 files)
- `profile/v5_calibration_v2.json` (`130,090 B`, `EE26800B6119...`)
- `profile/v5_calibration_v2.sha256.txt` (`430 B`, `EA3F71973D25...`)
- `profile/V5_STAGE4C_RTX2050_PROFILE.md` (`3,922 B`, `95F29EBB774C...`)

### 2.4 `analysis/` (17 files: 15 PNGs + script + report)
- `analysis/graphs/01_normal_vs_graph_e2e_latency.png` through `15_gpu_memory_and_utilization.png` (`15 / 15` non-empty, `35,371 B – 143,847 B`)
- `analysis/V5_STAGE4C_RTX2050_ANALYSIS.md` (`12,684 B`, `0BE5CB0D41C4...`)
- `analysis/generate_v5_rtx2050_analysis.py` (`20,042 B`, `32897B827748...`)

### 2.5 `reports/` (7 files)
- `reports/V5_STAGE4C_RTX2050_PREFLIGHT.md` (`1,439 B`, `9A830ED30C6C...`)
- `reports/V5_RTX2050_POST_UPDATE_AUDIT.md` (`7,548 B`, `D61EE876563F...`)
- `reports/V5_RTX2050_POST_CALIBRATION_COMPATIBILITY.md` (`10,599 B`, `8E00CDEC59AA...`)
- `reports/V5_STAGE4C_RTX2050_CALIBRATION.md` (`7,377 B`, `A4613659879A...`)
- `reports/V5_STAGE4C_RTX2050_PROFILE.md` (`3,922 B`, `95F29EBB774C...`)
- `reports/V5_STAGE4C_RTX2050_EVALUATION.md` (`7,619 B`, `6B710E39FAD7...`)
- `reports/V5_STAGE4C_RTX2050_ANALYSIS.md` (`12,684 B`, `0BE5CB0D41C4...`)

### 2.6 `manifests/` & Root (4 files + ZIP)
- `manifests/package_sha256_manifest.txt` (49 entries)
- `manifests/calibration_sha256_manifest.txt` (`841 B`, `EA10DE152A41...`)
- `manifests/evaluation_sha256_manifest.txt` (`630 B`, `0F959F9AEDBE...`)
- `manifests/historical_integrity_verification.json` (`VERIFIED`, 108 historical + 18 RTX 5060 Ti)
- `README.md` (package overview & structure)
- `V5_RTX2050_EVIDENCE_PACKAGE.zip` (`1,194,284 B`, `25D416AC4F65EBEB629EC62AD58B37778728A7BC59A9082361D3831EA9EADE24`)

---

## 3. Reproducibility Instructions

1. **Verify Package Integrity:**
   ```powershell
   python -c "import hashlib, pathlib; root=pathlib.Path('artifacts/v5/rtx2050'); [assert_(hashlib.sha256((root/p).read_bytes()).hexdigest().upper()==h) for h,p in (l.split(None,1) for l in (root/'manifests/package_sha256_manifest.txt').read_text().splitlines() if l.strip())]"
   ```
2. **Run V5 CPU-Only Unit Tests:**
   ```powershell
   $env:CUDA_VISIBLE_DEVICES=""; python -m pytest tests/v5 -v
   ```
3. **Regenerate Visualizations (CPU-only, read-only):**
   ```powershell
   $env:CUDA_VISIBLE_DEVICES=""; python scripts/generate_v5_rtx2050_analysis.py
   ```
4. **Re-run Held-Out `D_eval` on Native RTX 2050 (if ever reproduced):**
   ```powershell
   python benchmarks/evaluate_v5_deval.py --profile profiles/rtx2050/v5_calibration_v2.json --output-dir results/v5/rtx2050 --expected-sha256 EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3
   ```

---

## 4. Stop Gate

Stage 4C-5 is **complete and verified**. Cross-GPU comparison has **not** been started.
