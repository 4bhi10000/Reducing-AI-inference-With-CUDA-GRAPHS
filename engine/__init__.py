"""Generalized adaptive CUDA execution engine package."""

from engine.adaptive_executor import AdaptiveExecutor, ExecutionDecision
from engine.compatibility_checker import CompatibilityChecker, CompatibilityReport
from engine.cuda_graph_executor import CUDAGraphExecutor, CapturedGraphHandle
from engine.normal_cuda_executor import NormalCUDAExecutor
from engine.workload_profiler import WorkloadProfiler, WorkloadRecord
from engine.workload_registry import RegisteredWorkload, WorkloadRegistry, create_default_registry

__all__ = [
    "AdaptiveExecutor",
    "ExecutionDecision",
    "CompatibilityChecker",
    "CompatibilityReport",
    "CUDAGraphExecutor",
    "CapturedGraphHandle",
    "NormalCUDAExecutor",
    "WorkloadProfiler",
    "WorkloadRecord",
    "RegisteredWorkload",
    "WorkloadRegistry",
    "create_default_registry",
]
