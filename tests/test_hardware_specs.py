"""Tests for hardware_specs module."""

import pytest
import torch

from llm4llm.optimizer.hardware_specs import (
    GPU_SPECS,
    GPUSpec,
    RooflineResult,
    compute_roofline,
    get_gpu_spec,
    list_supported_gpus,
    normalize_gpu_name,
    theoretical_time,
)


class TestGPUSpecs:
    """Tests for GPU specifications database."""
    
    def test_supported_gpus_not_empty(self):
        """Test that we have supported GPUs defined."""
        gpus = list_supported_gpus()
        assert len(gpus) >= 4
        assert "A100-PCIE-80GB" in gpus
        assert "A100-SXM4-80GB" in gpus
        assert "A800-80GB" in gpus
        assert "RTX-3090" in gpus
    
    def test_gpu_spec_has_required_fields(self):
        """Test that all GPU specs have required fields."""
        for name, spec in GPU_SPECS.items():
            assert isinstance(spec, GPUSpec)
            assert spec.fp16_tflops > 0
            assert spec.fp32_tflops > 0
            assert spec.bf16_tflops > 0
            assert spec.memory_bandwidth_gbps > 0
            assert spec.sm_count > 0
    
    def test_a100_sxm4_has_higher_bandwidth_than_pcie(self):
        """Test that SXM4 variant has higher memory bandwidth."""
        pcie = GPU_SPECS["A100-PCIE-80GB"]
        sxm4 = GPU_SPECS["A100-SXM4-80GB"]
        assert sxm4.memory_bandwidth_gbps > pcie.memory_bandwidth_gbps
    
    def test_rtx_3090_lower_than_a100(self):
        """Test that RTX 3090 has lower compute than A100."""
        a100 = GPU_SPECS["A100-SXM4-80GB"]
        rtx = GPU_SPECS["RTX-3090"]
        assert rtx.tensor_fp16_tflops < a100.tensor_fp16_tflops


class TestNormalizeGPUName:
    """Tests for GPU name normalization."""
    
    def test_a100_pcie_variants(self):
        """Test A100 PCIE name variants."""
        assert normalize_gpu_name("NVIDIA A100-PCIE-80GB") == "A100-PCIE-80GB"
        assert normalize_gpu_name("NVIDIA A100 80GB PCIe") == "A100-PCIE-80GB"
        assert normalize_gpu_name("A100 PCIe") == "A100-PCIE-80GB"
    
    def test_a100_sxm4_variants(self):
        """Test A100 SXM4 name variants."""
        assert normalize_gpu_name("NVIDIA A100-SXM4-80GB") == "A100-SXM4-80GB"
        assert normalize_gpu_name("NVIDIA A100 80GB SXM") == "A100-SXM4-80GB"
        assert normalize_gpu_name("A100 SXM") == "A100-SXM4-80GB"
    
    def test_a800_variants(self):
        """Test A800 name variants."""
        assert normalize_gpu_name("NVIDIA A800 80GB PCIe") == "A800-80GB"
        assert normalize_gpu_name("A800") == "A800-80GB"
    
    def test_rtx_3090_variants(self):
        """Test RTX 3090 name variants."""
        assert normalize_gpu_name("NVIDIA GeForce RTX 3090") == "RTX-3090"
        assert normalize_gpu_name("GeForce RTX 3090") == "RTX-3090"
        assert normalize_gpu_name("RTX 3090") == "RTX-3090"
    
    def test_unknown_gpu_returns_original(self):
        """Test that unknown GPU names are returned as-is."""
        assert normalize_gpu_name("Unknown GPU") == "Unknown GPU"


class TestRoofline:
    """Tests for roofline analysis."""
    
    @pytest.fixture
    def a100_spec(self):
        """Get A100 SXM4 spec for testing."""
        return GPU_SPECS["A100-SXM4-80GB"]
    
    def test_memory_bound_kernel(self, a100_spec):
        """Test detection of memory-bound kernel."""
        # Low arithmetic intensity (0.4 FLOP/byte)
        result = compute_roofline(
            flops=17_596_416,
            memory_bytes=43_982_848,
            gpu_spec=a100_spec,
            dtype="bf16",
        )
        assert result.bound == "memory"
        assert result.arithmetic_intensity < result.ridge_point
    
    def test_compute_bound_kernel(self, a100_spec):
        """Test detection of compute-bound kernel."""
        # High arithmetic intensity (matmul-like)
        # For large matmul M=N=K=4096: 2*M*N*K FLOPs, 3*M*N*4 bytes
        flops = 2 * 4096 * 4096 * 4096  # 137B FLOPs
        memory_bytes = 3 * 4096 * 4096 * 4  # 192 MB
        
        result = compute_roofline(
            flops=flops,
            memory_bytes=memory_bytes,
            gpu_spec=a100_spec,
            dtype="bf16",
        )
        assert result.bound == "compute"
        assert result.arithmetic_intensity > result.ridge_point
    
    def test_efficiency_calculation(self, a100_spec):
        """Test efficiency calculation with achieved time."""
        result = compute_roofline(
            flops=1_000_000_000,  # 1 GFLOP
            memory_bytes=10_000_000,  # 10 MB
            gpu_spec=a100_spec,
            dtype="bf16",
            achieved_time_us=100.0,
        )
        
        assert result.efficiency is not None
        assert 0 < result.efficiency <= 1.0
        
        headroom = result.optimization_headroom()
        assert headroom is not None
        assert 0 <= headroom <= 100.0
    
    def test_no_achieved_time(self, a100_spec):
        """Test roofline without achieved time."""
        result = compute_roofline(
            flops=1_000_000,
            memory_bytes=1_000_000,
            gpu_spec=a100_spec,
        )
        
        assert result.efficiency is None
        assert result.optimization_headroom() is None
    
    def test_theoretical_time_helper(self, a100_spec):
        """Test theoretical_time convenience function."""
        time_us = theoretical_time(
            flops=1_000_000_000,
            memory_bytes=10_000_000,
            gpu_spec=a100_spec,
        )
        
        assert time_us > 0
        assert isinstance(time_us, float)


class TestGetGPUSpec:
    """Tests for GPU spec detection."""
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_get_current_gpu_spec(self):
        """Test getting spec for current GPU."""
        spec = get_gpu_spec()
        # May be None if GPU not in database, but shouldn't raise
        if spec is not None:
            assert isinstance(spec, GPUSpec)
            assert spec.fp16_tflops > 0
    
    def test_get_spec_invalid_device(self):
        """Test handling of invalid device."""
        # Should return None, not raise
        result = get_gpu_spec(device=999)
        assert result is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
