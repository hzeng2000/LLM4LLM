"""Optimizer module: kernel optimization agent and utilities."""

from llm4llm.optimizer.kernel_optimizer import (
    KernelOptimizationAgent,
    KernelOptimizationConfig,
    optimize_task,
    optimize_code,
)
from llm4llm.optimizer.hardware_specs import (
    GPU_SPECS,
    GPUSpec,
    get_gpu_spec,
    compute_roofline,
    RooflineResult,
)
from llm4llm.optimizer.perf_analyzer import (
    KernelPerfAnalyzer,
    PerfAnalysis,
    analyze_task_dir as analyze_perf,
)
from llm4llm.optimizer.rag_retriever import (
    TritonRAGRetriever,
    RAGConfig,
    retrieve_examples,
    get_rag_context,
)

__all__ = [
    # Kernel optimization (preferred API)
    "KernelOptimizationAgent",
    "KernelOptimizationConfig",
    "optimize_task",

    "optimize_code",
    # Hardware
    "GPU_SPECS",
    "GPUSpec",
    "get_gpu_spec",
    "compute_roofline",
    "RooflineResult",
    # Performance
    "KernelPerfAnalyzer",
    "PerfAnalysis",
    "analyze_perf",
    # RAG
    "TritonRAGRetriever",
    "RAGConfig",
    "retrieve_examples",
    "get_rag_context",
]

