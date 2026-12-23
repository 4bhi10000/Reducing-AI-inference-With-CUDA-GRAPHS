# V5 Stage 4B — RTX 5060 Ti Environment Verification

**Recorded UTC:** `2026-12-20T03:50:03.840303+00:00`  
**Collection Method:** Live detection via dedicated venv Python, PyTorch CUDA properties, `nvidia-smi`, and `.git/HEAD` (no previously cached hardware values reused).

| Property | Live Detected Value |
|---|---|
| GPU Name | `NVIDIA GeForce RTX 5060 Ti` |
| Compute Capability | `12.0` (`multi_processor_count: 36`) |
| Total VRAM | `17,102,864,384` bytes (`16311` MiB / `15.93` GiB) |
| Device Count | `1` |
| NVIDIA Driver (KMD) | `610.88` |
| CUDA Driver (UMD) | `13.3` |
| CUDA Runtime (PyTorch) | `13.0` |
| cuDNN Version | `92400` |
| Idle Telemetry (`nvidia-smi`) | `50 °C`, `0 %` util, `1198 / 16311 MiB`, `29.23 W`, SM `2610 MHz`, Mem `14001 MHz` |
| CUDA Available | `True` |
| Python Executable | `C:\Users\admin\Desktop\CUDA-GPU-Environment\.venv\Scripts\python.exe` |
| Python Version | `3.12.10 (tags/v3.12.10:0cc8128, Apr  8 2025, 12:21:36) [MSC v.1943 64 bit (AMD64)]` |
| PyTorch Version | `2.14.1+cu130` |
| Operating System | `Windows-11-10.0.26300-SP0` |
| Git Branch / Commit | `refs/heads/main` / `f4717268db5169a8be4983fe6cde46a876ad89e9` |
| Git CLI Status | `unavailable (git not installed in PATH)` |

*Note:* The RTX 5060 Ti outputs are isolated strictly under `results/v5/rtx5060ti/` (subdirectories: `raw/`, `residuals/`, `manifests/`, `telemetry/`, `validation/`, `logs/`). No RTX 2050 data or directories are used.
