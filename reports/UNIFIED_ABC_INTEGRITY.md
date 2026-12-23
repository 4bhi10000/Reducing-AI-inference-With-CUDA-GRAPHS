# Unified A + B + C Cross-GPU Synthesis — Integrity & Reproducibility Manifest

**Date:** `2026-12-20`  
**Scope:** Analysis and documentation only. Zero benchmarks rerun, zero GPU calibrations performed, zero existing source, experiment, profile, report, or historical files modified.

---

## 1. Source Files Used & SHA-256 Checksums

All hashes below come from the pre-synthesis workspace snapshot (`t6_before.txt`, recorded before creating any unified outputs). No write operation targeted any path listed in this section.

### Experiment A — RTX 2050 Baseline (`results/extended_workloads/`, `results/generalized/`)

| SHA-256 | Source File |
|---|---|
| `D49BB72A33ED0F42E7C7EB176D31F38C9782ECE3F4C641B633A1CB3627361320` | `results/extended_workloads/extended_config.json` |
| `56C47E5C94A976B8C9FAB8B18B41C0FE75248930442F27CACE9C77AB032BADB5` | `results/extended_workloads/extended_mlp_results.csv` |
| `412AB4C44147634EC16312D563345FECBFCC1A343174A80FBDB56C8C91D53510` | `results/extended_workloads/extended_cnn_results.csv` |
| `BAB473D4418BC1032B4056FC592724918C1F8486D5BBF4E2D07D777B1E46B2AA` | `results/extended_workloads/extended_transformer_results.csv` |
| `6AD18A82654ACA8ACA85B4E39107AA95258F054F28E67107AAAF441569CE1CBD` | `results/extended_workloads/extended_generalization_summary.csv` |
| `7EB70257593DA06F682A3DDDA54A9D260D4FC514F645237F5CA74B08F8DA61A6` | `results/extended_workloads/extended_skipped_configs.csv` |
| `0571D1A971D3B42F2E8741ADCA13D5BAFE084E7B10B53EBE3D7EA3652969070F` | `results/generalized/mlp/mlp_results.csv` |
| `85C891E4ABAD4BFBBA22C2108CDA52FAB8230647971040E039120E4AE2C5DFFE` | `results/generalized/cnn/cnn_results.csv` |
| `159F43725A49550C0C31306ABF8BBE276F02DEE818452E4A9375A03EF59222B1` | `results/generalized/transformer/transformer_results.csv` |

### Experiment B — RTX 2050 → RTX 5060 Ti Transfer (`results/rtx5060ti/comparison_b/`)

| SHA-256 | Source File |
|---|---|
| `D3AC8FD31B94D1E0862DA0F188D65B3DF4B25754BDC38C6F1B36AFD460A87399` | `results/rtx5060ti/comparison_b/comparison_b_config.json` |
| `B974B04199EDD7525967D6C2CFB213A792EEC1BCB7A9CB475EC8C6ED61E3C937` | `results/rtx5060ti/comparison_b/extended_config.json` |
| `2082BAAE35B9BCAB7503794B7C64E56BF3D7A9B99CAEC53A709F0610243DB7CB` | `results/rtx5060ti/comparison_b/extended_mlp_results.csv` |
| `96E6A53447DB22177DA0FB476746C38B3B9F0EAF71039236F964FBCC0462C30B` | `results/rtx5060ti/comparison_b/extended_cnn_results.csv` |
| `F7EFEE1968B22B853A557749FCB88D4DA6AA01A04C7A2F05012B14E961A86B29` | `results/rtx5060ti/comparison_b/extended_transformer_results.csv` |
| `75E7F4A0E3F8E4E1066DB4B8A849504769A23F6506DF2C5C59E59C4CE200CA52` | `results/rtx5060ti/comparison_b/extended_generalization_summary.csv` |
| `7EB70257593DA06F682A3DDDA54A9D260D4FC514F645237F5CA74B08F8DA61A6` | `results/rtx5060ti/comparison_b/extended_skipped_configs.csv` |
| `4A95DC25214B3D38556D9FA771F368FB9D311ABD6EFA45B11FE15AE43E51419B` | `results/rtx5060ti/comparison_b/raw/extended_mlp_trials.csv` |
| `35F3836F88CE1A95C8F690431E71D36DAFDAF56A6AFC92F9E30FC37CD842E751` | `results/rtx5060ti/comparison_b/raw/extended_cnn_trials.csv` |
| `EC1522499363441000251A69215DD979A35CD2B9A7EE33FD51C5211B3BF2BBEF` | `results/rtx5060ti/comparison_b/raw/extended_transformer_trials.csv` |

### Experiment C — RTX 5060 Ti Local Calibration (`results/rtx5060ti/`)

| SHA-256 | Source File |
|---|---|
| `5BBEA85FC524A87D613AC09B130EF0A019F15A86AA8DA3195C0099680E1BDFF3` | `results/rtx5060ti/extended_workloads/extended_config.json` |
| `D69F9DBE3D322D6D686CD78CA2823968615F8D330621128B0217954FEF7F2DDA` | `results/rtx5060ti/extended_workloads/extended_mlp_results.csv` |
| `ED2DB764F0E7281273F17E2C3DDF7BB02C26CC49EC6761E05A92DEF2AF57788C` | `results/rtx5060ti/extended_workloads/extended_cnn_results.csv` |
| `E396E46903DEDDB34D0191473D6943ED6E7CB9DB426EDECF1D158EF724C9CDD0` | `results/rtx5060ti/extended_workloads/extended_transformer_results.csv` |
| `650D5764053DC7CACBA3D88BABF2E861EFEC6E5F8BB3F2BF904450E00A3AB748` | `results/rtx5060ti/extended_workloads/extended_generalization_summary.csv` |
| `7EB70257593DA06F682A3DDDA54A9D260D4FC514F645237F5CA74B08F8DA61A6` | `results/rtx5060ti/extended_workloads/extended_skipped_configs.csv` |
| `9D2AE1DC65AA4E87CBDAE6BA8F42FB6E63885B197C9D6BE42FB73FE7B3CD1AB3` | `results/rtx5060ti/raw/extended_mlp_trials.csv` |
| `4FDA59C2C8B73951F9E655EBC1E8FC304497E2C4338A4554D9190482CF40708B` | `results/rtx5060ti/raw/extended_cnn_trials.csv` |
| `542CF1E4CB67AB88D93550A42B8D8574B56E288538AF257BB7E6A7C3D842902A` | `results/rtx5060ti/raw/extended_transformer_trials.csv` |
| `39DA197262274F57B22DEE28420AF09EE044ED7AFE6983B63A352C270F8B31CE` | `results/rtx5060ti/raw/gpu_monitor_extended.csv` |
| `704747400315DFB075CD8FD5B31A8A08EBA8F990448588EB005B63D12C52CAC5` | `results/rtx5060ti/generalized/mlp/mlp_results.csv` |
| `BCA526B88D5905D9D98382788BD71E5557943BF6AC5026A5F69E6C29274A38CC` | `results/rtx5060ti/generalized/cnn/cnn_results.csv` |
| `3F284B69002990DE33BFCCF1735DBF962001F288DD90B7E7CB73FAE5135434E1` | `results/rtx5060ti/generalized/transformer/transformer_results.csv` |

### Calibration Profiles & Prior Reports (Unchanged)

| SHA-256 | File |
|---|---|
| `7427F0D7BFBC6CE160C5586DF9EFA8CEA51F573EAA6AD8B753DCBA14F6BF068D` | `profiles/rtx2050/extended_anchors.json` |
| `E6E47DB912B9A5767ACE2D5216C762344EA600A555A44E97AE5ECB4C417CDCEE` | `profiles/rtx2050/extended_anchors.csv` |
| `40FE79EF65B15638515DC28B0BA05ECC097CF589F217E158717B63F65EEF6F85` | `profiles/rtx2050/extended_anchors_v1.json` |
| `995A662038CC602D934CABECB804D5CF7F2247FB80C9E77E2BF832E01D1723F0` | `profiles/rtx5060ti/extended_anchors.json` |
| `E94C6CD7832B2F4BF9B546282A83781BAE74D083B330A32AEBBFB524203C0029` | `reports/EXTENDED_WORKLOAD_EXPERIMENTS.md` |
| `488DE50C828044A517D6DAB2E01D39DE494CFAB3793B1A5F2B4901EC569A94F5` | `reports/GENERALIZED_FRAMEWORK_VALIDATION.md` |
| `37104918FD7FAFA9A5B9C168C4B63C21B4507E8543D6D9E6C4224CD24809BE53` | `reports/RTX5060TI_VALIDATION.md` |
| `E80A030D557692F2B0D52580DAF7BBA78B230106F54E297694648F36EF49EF59` | `reports/RTX2050_VS_RTX5060TI.md` |
| `ED6FE3353873926242FEA7F7F0B5C577964E7D84E68D6D57901235F2CDD6C29F` | `reports/comparison_b/COMPARISON_B_RESULTS.md` |

### Key Protected Engine & Benchmark Files (Unchanged)

| SHA-256 | File |
|---|---|
| `93C20A1C2B9CDF795CB309B80C0EAFD4457662339640EE53182F717C29EE8874` | `engine/generalizing_selector.py` |
| `E50DFADFCF0011CCD290417AC2AFB1B2926C41C65FA37637763A8E6AF2313891` | `engine/adaptive_executor.py` |
| `4CBBF82C949A38418FF352958B7F84920B15102984A48A646A8ECDC0A387705A` | `engine/hardware_profile.py` |
| `488A8FD06305961CE5BB8093A7200863544A6051E5B24D567DEA1366BFCAD678` | `benchmarks/run_extended_experiments.py` |
| `E57C0C06E57B1E30B8EA62F1DB37E8299133DD23A70112EC9E3015FDC108C4EB` | `benchmarks/run_cross_gpu_validation.py` |

---

## 2. Newly Created Unified Artifacts (`12` Retained Workspace Files + Temporary Scratch Files)

### Retained Workspace Files (`12` Files)

#### Reports (`2` New Files)
- `reports/UNIFIED_ABC_CROSS_GPU_SYNTHESIS.md`
- `reports/UNIFIED_ABC_INTEGRITY.md` *(this manifest)*

#### Graphs (`graphs/unified_abc/` — `10` New PNGs, Sizes & Prior SHA-256 Verified)

| SHA-256 | Size (B) | File |
|---|---:|---|
| `6DEBA90206EFA1CE686EF7C99AA4F73E168C9AB545253DB23179D876F193B231` | 111,931 | `graphs/unified_abc/01_overall_decision_accuracy_abc.png` |
| `AD8BEAD6343FA2B40E7EEECC0F626556BD834EB897ADB9FC039276FE4E2605E6` | 65,184 | `graphs/unified_abc/02_harmful_vs_conservative_mispredictions.png` |
| `DFEB6181E44F057087EC92CD189421B79A05183F65C7DD1280D493913DADBD12` | 89,121 | `graphs/unified_abc/03_total_regret_comparison.png` |
| `5185FE85E15A62923DF996321AAE1F81EA7F64A922A8FA23C949145657578705` | 67,673 | `graphs/unified_abc/04_regret_by_workload_family.png` |
| `B531FEEDB0574F0D0FCFDFC3E58BA80A32F5A79D7286507AA055B61B6FCF7F0B` | 77,286 | `graphs/unified_abc/05_accuracy_by_expected_replays.png` |
| `30643EBAD549131D394FFF4CAE5872E00196264A9CD2DBA7466E7F4E281A8EE9` | 91,222 | `graphs/unified_abc/06_accuracy_by_batch_size.png` |
| `6A07FA28EF856A0AFE72FD5FAF361248A1B495DDB393D66FA7FF579E08D1B634` | 91,796 | `graphs/unified_abc/07_actual_speedup_distributions.png` |
| `FC27691CCB56104DC2EC19C6FE1CF2A073DFFE8DFC79BEA754ADC5662D80B6BF` | 114,869 | `graphs/unified_abc/08_b_vs_c_prediction_bias.png` |
| `B6FF07EEA0E1CCF88BFF2BA551EEB206A51997E10D12C8C34A8E48F18C899FB3` | 189,734 | `graphs/unified_abc/09_n10_boundary_failure_analysis.png` |
| `508E4071D6E4D9C08CD8770CD857D8CD7E03A049F667D1307EEF1F7A161A0E21` | 90,985 | `graphs/unified_abc/10_b_vs_c_decision_comparison_matrix.png` |

### Temporary Synthesis Scratch Files Retained Outside the Workspace

Location: `C:\Users\admin\.gemini\antigravity\brain\4175c9f4-9b7b-4c49-80a8-710124ba6539\scratch\`

- `build_unified_abc.py`
- `t6_before.txt` *(pre-synthesis workspace snapshot, 401 entries)*
- `unified_by_arch.csv` (`30` rows)
- `unified_by_batch.csv` (`18` rows)
- `unified_by_family.csv` (`9` rows)
- `unified_by_group.csv` (`9` rows)
- `unified_by_reps.csv` (`12` rows)
- `unified_metrics.json`

*(Earlier-task scratch files in the same directory are also retained: `after_hashes.txt`, `analysis_output.txt`, `analyze_comparison_b.py`, `baseline_hashes.txt`, `convert_rtx2050_v1.py`, `t2_baseline_hashes.txt`, `t2_check_hashes.txt`, `t3_after_hashes.txt`, `t4_after_hashes.txt`, `t5_after_run.txt`, `t5_before_run.txt`, `validate_comparison_b.py`.)*

---

## 3. Missing / Non-Comparable / Unverified Data

1. **Experiment A raw per-trial CSVs:** Not present in `results/extended_workloads/`; therefore Experiment A's reported median latencies cannot be independently recalculated from raw trials (**marked unverified at raw-trial level**). Experiments B and C (`1,092` trials each) were both independently recalculated and matched summary CSVs within `atol=1e-9`.
2. **Experiment A `graph_capture_ms` and `is_cross_gpu_transfer` columns:** Absent from A's CSV schema (present in B and C).
3. **Experiment A continuous GPU telemetry:** Not saved in the repository (C has `213` 1s samples; B has pre-/post-run `nvidia-smi` snapshots only).
4. **Experiment A `extended_config.json`:** Omits `python_version` and `hardware_profile` dict (`Python 3.14.7` and driver `581.29` come from `reports/EXTENDED_WORKLOAD_EXPERIMENTS.md` and `profiles/rtx2050/extended_anchors.json`).
5. **Absolute ms regret comparability:** A ran on RTX 2050 (4–7× slower than RTX 5060 Ti), so millisecond regret is directly comparable only between **B and C**, not A vs B/C.
6. **Warmup / calibration difference:** Transferred RTX 2050 anchors in B used `warmup_iterations=50, calibration_trials=7`; `run_extended_experiments.py` uses `WARMUP_ITERATIONS=30, calibration_trials=5` for local calibration and `TRIALS=7` for evaluation.
7. **Precision note on `N=10` Normal latency ratio:** Overall B median `pred_normal_ms / actual_normal_ms` is **`5.14×`** (`5.1368×`); specifically on the `N=10` subset (`39` configs) it is **`5.21×`** (`5.2081×`).

---

## 4. Integrity Confirmation

- **Raw experiment data modified:** **No.**
- **Engine / executor / selector / model / benchmark files modified:** **No.**
- **Calibration profiles modified:** **No.**
- **Existing reports or graphs overwritten:** **No.**
- **Only new files created in workspace:** `graphs/unified_abc/*.png` (`10` files), `reports/UNIFIED_ABC_CROSS_GPU_SYNTHESIS.md`, and `reports/UNIFIED_ABC_INTEGRITY.md`.
- **Verification method note:** Source hashes in Section 1 come from the pre-synthesis snapshot `t6_before.txt` (`401` files). Post-synthesis independent re-hashing of the 46 listed source files was **not independently re-verified** because sequential `Get-FileHash` exceeded the 10-second synchronous command timeout and was canceled per audit instructions. Zero write tools targeted any pre-existing workspace file during synthesis; this audit updated only `reports/UNIFIED_ABC_INTEGRITY.md` to distinguish retained workspace files from temporary scratch files.
