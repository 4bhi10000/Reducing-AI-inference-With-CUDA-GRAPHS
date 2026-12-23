# Adaptive CUDA Dashboard

**Confidence-Aware, Hardware-Specific Adaptive CUDA Execution**  
*Intelligent GPU Execution and Performance Analytics Platform*

Interactive dark-themed Streamlit platform combining live adaptive CUDA execution, a Model Inference Lab (pretrained image classification & synthetic workload testing), and preserved RTX 2050 and RTX 5060 Ti held-out research evidence.

## Installation & Environment

Ensure Python `3.14.7` (with PyTorch CUDA, `torchvision`, `Pillow`, `streamlit`, `plotly`, `pandas`) is available:
```powershell
& "C:\Users\abhir\AppData\Local\Python\pythoncore-3.14-64\python.exe" -c "import streamlit, plotly, pandas, torch, torchvision, PIL; print(streamlit.__version__, torch.__version__, torchvision.__version__)"
```

## Starting the Dashboard (PowerShell)

```powershell
& "C:\Users\abhir\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m streamlit run dashboard/app.py
```

Or headless:
```powershell
& "C:\Users\abhir\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m streamlit run dashboard/app.py --server.headless true
```

## Application Pages

1. **Overview:** Live GPU telemetry, active native profile checksum, and historical held-out evaluation summary.
2. **Live Adaptive Execution:** Configure architecture (`MLP`, `CNN`, `Transformer`), batch size `B`, repetitions `N`, warmup, and trials; runs real CUDA execution through the Adaptive Decision Engine only when **Run Live Adaptive Execution** is clicked.
3. **Model Inference Lab:**
   - **Tab A — Pretrained Image Classification:** Upload `JPG`/`JPEG`/`PNG`/`WEBP` images, select official `torchvision` pretrained models (`ResNet-18`, `MobileNetV3-Small`) or upload validated `.pt`/`.pth`/`.ckpt` checkpoints (`weights_only=True`), compare Normal vs CUDA Graph inference with output equivalence validation, and view Top-1/Top-5 predictions, latency, throughput, and peak VRAM.
   - **Tab B — Synthetic Tensor Workload Testing:** Benchmark `MLP`, `CNN`, and `Transformer` baselines using `Adaptive Selection`, `Normal CUDA`, or `CUDA Graph` with Plotly performance comparison charts and filterable **Experiment History**.
4. **Adaptive Decision Engine:** 8-step breakdown of hardware match, compatibility, calibration sufficiency, prediction intervals, `T_g_upper + M < T_n_lower`, confidence gating (`HIGH`/`MEDIUM`/`LOW`), and fallback reasons.
5. **GPU Monitor:** On-demand `nvidia-smi` telemetry (`N/A` for unavailable metrics).
6. **Research Analytics:** Read-only viewer for preserved RTX 2050 and RTX 5060 Ti held-out evaluation evidence (`artifacts/v5/`).
7. **GPU Performance Comparison:** Side-by-side historical held-out `D_eval` comparison with workload and metric filters.

## Safety Restrictions

- **Native-Only Profile Loading:** Never loads another GPU's frozen profile; missing/mismatched hardware falls back to `Normal CUDA` (`LOW` confidence).
- **Read-Only Evidence:** Frozen profiles (`profiles/`), `D_fit`, `D_res`, `D_eval`, historical experiments, and `artifacts/v5/` are never modified.
- **Isolated Live Storage:** Live dashboard and lab runs are written strictly to `results/v5/dashboard_runs/` and never become calibration data.
- **Safe Checkpoint Loading:** Uploaded `.pt`/`.pth`/`.ckpt` files are validated for extension/size and loaded strictly with `torch.load(..., weights_only=True)`.
