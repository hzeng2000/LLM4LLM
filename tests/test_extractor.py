"""Tests for the extractor module."""

import pytest
import torch
import torch.nn as nn

from llm4llm.extractor import FXTracer, TaskSerializer
from llm4llm.extractor.profiler import HotspotInfo


class SimpleModule(nn.Module):
    """Simple test module."""
    
    def __init__(self, hidden_size: int = 128):
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        x = self.norm(x)
        return x


class TestFXTracer:
    """Tests for FXTracer."""
    
    def test_trace_simple_module(self):
        """Test tracing a simple module."""
        tracer = FXTracer()
        module = SimpleModule()
        inputs = (torch.randn(2, 128),)
        
        traced = tracer.trace_module(module, inputs)
        
        assert traced.graph_module is not None
        assert len(traced.captured_inputs) == 1
        assert traced.captured_inputs[0].shape == (2, 128)
        assert traced.config.get("hidden_size") == 128
    
    def test_generate_source(self):
        """Test source code generation."""
        tracer = FXTracer()
        module = SimpleModule()
        inputs = (torch.randn(2, 128),)
        
        traced = tracer.trace_module(module, inputs)
        source = tracer.generate_source(traced, class_name="TestModule")
        
        assert "class TestModule(nn.Module):" in source
        assert "def forward(" in source
        assert "import torch" in source


class TestTaskSerializer:
    """Tests for TaskSerializer."""
    
    def test_save_and_load_task(self, tmp_path):
        """Test saving and loading task artifacts."""
        tracer = FXTracer()
        serializer = TaskSerializer(workspace_dir=str(tmp_path))
        
        module = SimpleModule()
        inputs = (torch.randn(2, 128),)
        
        traced = tracer.trace_module(module, inputs)
        hotspot = HotspotInfo(
            module_type="SimpleModule",
            module_name="SimpleModule",
            caller="Model",
            depth=0,
            total_time_ms=1.0,
            self_time_ms=1.0,
            call_count=10,
        )
        
        task_dir = serializer.save_task(
            traced_module=traced,
            hotspot_info=hotspot,
            model_name="test_model",
        )
        
        # Verify files exist
        assert (task_dir / "input_tensors.pt").exists()
        assert (task_dir / "meta_data.json").exists()
        assert (task_dir / "extract_source.py").exists()
        
        # Load and verify
        loaded = serializer.load_task(task_dir)
        assert loaded["metadata"].model_name == "test_model"
        assert loaded["metadata"].module_name == "SimpleModule"
        assert len(loaded["input_tensors"]) == 1
