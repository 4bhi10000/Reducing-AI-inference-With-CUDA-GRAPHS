CUDA GRAPHS PROJECT — SCREENSHOT EVIDENCE
==========================================

These screenshots were supplied during the experiment conversation.
They have been cropped to remove excess outer margins and renamed in
the order of the experiment workflow.

01_environment_and_setup/
  01_gpu_detection_nvidia_smi.png
      NVIDIA GeForce RTX 5060 Ti, driver and GPU memory shown by nvidia-smi.
  02_python_and_cuda_toolkit_versions.png
      Python 3.11.9, pip and CUDA Toolkit 13.5 compiler version.
  03_virtual_environment_and_pip_setup.png
      Creation/activation of the virtual environment and pip upgrade.
  04_pytorch_cuda_installation.png
      PyTorch 2.11.0+cu130 and torchvision installation output.
  05_pytorch_cuda_gpu_verification.png
      PyTorch CUDA 13.0 verification, CUDA availability and RTX 5060 Ti.

02_benchmark_execution/
  06_benchmark_model_and_start.png
      Benchmark startup, GPU information and MLP architecture.
  07_batch_size_1_results.png
      Batch size 1 measurements and output validation.
  08_batch_size_16_results.png
      Batch size 16 measurements and output validation.
  09_batch_size_64_results.png
      Batch size 64 measurements and output validation.
  10_batch_size_256_results.png
      Batch size 256 measurements and output validation.
  11_batch_size_1024_and_raw_results_saved.png
      Batch size 1024 measurements and raw CSV save message.

Notes:
- The earlier failed CUDA Graph validation attempt was intentionally excluded.
- These are screenshots of the output actually supplied; no missing
  final summary screen or graph screenshot has been fabricated.
- The last supplied benchmark screenshot shows the raw results save
  message. Capture the final benchmark summary after confirming that
  summary_results.csv and experiment_config.json were written.
