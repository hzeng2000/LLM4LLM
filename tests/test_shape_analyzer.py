"""Tests for shape_analyzer module."""

import json
import pytest
import tempfile
from pathlib import Path

from llm4llm.extractor.shape_analyzer import (
    ShapeAnalyzer,
    ShapeAnalysis,
    DimensionInfo,
    analyze_task_dir,
    update_metadata_with_shape_analysis,
)


class TestShapeAnalyzer:
    """Tests for ShapeAnalyzer class."""
    
    @pytest.fixture
    def analyzer(self):
        return ShapeAnalyzer()
    
    def test_analyze_mlp_shapes(self, analyzer):
        """Test analysis of typical MLP shapes."""
        shapes = [
            [1, 1, 896],
            [1, 512, 896],
            [1, 2048, 896],
        ]
        
        analysis = analyzer.analyze_shapes(shapes, "Qwen2MLP")
        
        # batch_size and seq_len should be dynamic
        assert "batch_size" in analysis.dynamic_dims or "seq_len" in analysis.dynamic_dims
        # hidden_size should be static
        assert "hidden_size" in analysis.static_dims
        assert analysis.static_dims["hidden_size"] == 896
    
    def test_analyze_single_shape(self, analyzer):
        """Test analysis with single observed shape."""
        shapes = [[1, 1, 896]]
        
        analysis = analyzer.analyze_shapes(shapes, "Qwen2MLP")
        
        # Even with single observation, batch/seq should be marked dynamic
        assert "batch_size" in analysis.dynamic_dims
        assert "seq_len" in analysis.dynamic_dims
        assert "hidden_size" in analysis.static_dims
    
    def test_dimension_patterns_assigned(self, analyzer):
        """Test that dimension patterns are assigned correctly."""
        shapes = [[1, 512, 1024]]
        
        analysis = analyzer.analyze_shapes(shapes, "Qwen2MLP")
        
        assert 0 in analysis.dim_patterns
        assert 1 in analysis.dim_patterns
        assert 2 in analysis.dim_patterns
        
        assert analysis.dim_patterns[0] == "batch_size"
        assert analysis.dim_patterns[1] == "seq_len"
        assert analysis.dim_patterns[2] == "hidden_size"
    
    def test_benchmark_configs_generated(self, analyzer):
        """Test that benchmark configs are generated."""
        shapes = [[1, 1, 896]]
        
        analysis = analyzer.analyze_shapes(shapes, "Qwen2MLP")
        
        assert len(analysis.benchmark_configs) > 0
        
        # Should have configs for different scenarios
        config_names = [c["name"] for c in analysis.benchmark_configs]
        assert "decode_single" in config_names
        assert "prefill_short" in config_names


class TestParseShapeString:
    """Tests for shape string parsing."""
    
    @pytest.fixture
    def analyzer(self):
        return ShapeAnalyzer()
    
    def test_parse_simple_shape(self, analyzer):
        """Test parsing simple shape string."""
        shape_str = "((1, 896)) -> (1, 896)"
        shapes = analyzer._parse_shape_string(shape_str)
        
        assert len(shapes) == 1
        assert shapes[0] == [1, 896]
    
    def test_parse_nested_shape(self, analyzer):
        """Test parsing nested shape string."""
        shape_str = "((1, 14978, 896)) -> (1, 14978, 896)"
        shapes = analyzer._parse_shape_string(shape_str)
        
        assert len(shapes) == 1
        assert shapes[0] == [1, 14978, 896]
    
    def test_parse_empty_input(self, analyzer):
        """Test parsing shape with empty input."""
        shape_str = "() -> [(1, 14978, 896)]"
        shapes = analyzer._parse_shape_string(shape_str)
        
        # Should return empty since input is ()
        assert len(shapes) == 0


class TestDimensionInfo:
    """Tests for DimensionInfo dataclass."""
    
    def test_min_max_observed(self):
        """Test min/max observed values."""
        info = DimensionInfo(
            name="seq_len",
            is_dynamic=True,
            observed_values=[1, 512, 2048, 4096],
        )
        
        assert info.min_observed == 1
        assert info.max_observed == 4096
    
    def test_empty_observed(self):
        """Test with no observed values."""
        info = DimensionInfo(
            name="batch_size",
            is_dynamic=True,
            observed_values=[],
        )
        
        assert info.min_observed is None
        assert info.max_observed is None


class TestShapeAnalysis:
    """Tests for ShapeAnalysis dataclass."""
    
    def test_to_dict(self):
        """Test serialization to dictionary."""
        analysis = ShapeAnalysis(
            static_dims={"hidden_size": 896},
            dynamic_dims={
                "batch_size": DimensionInfo(
                    name="batch_size",
                    is_dynamic=True,
                    observed_values=[1, 4, 8],
                    suggested_range=(1, 32),
                ),
            },
            dim_patterns={0: "batch_size", 1: "hidden_size"},
            module_type="Test",
        )
        
        d = analysis.to_dict()
        
        assert d["static_dims"]["hidden_size"] == 896
        assert d["dynamic_dims"]["batch_size"]["observed"] == [1, 4, 8]
        assert d["dynamic_dims"]["batch_size"]["is_dynamic"] is True


class TestAnalyzeTaskDir:
    """Tests for analyze_task_dir function."""
    
    def test_analyze_existing_task(self):
        """Test analyzing an existing task directory."""
        task_dir = Path("workspace/Qwen2.5_Omni_3B/Qwen2MLP/0")
        
        if not task_dir.exists():
            pytest.skip("Test task directory not found")
        
        analysis = analyze_task_dir(task_dir)
        
        assert analysis.module_type == "Qwen2MLP"
        assert "hidden_size" in analysis.static_dims
    
    def test_analyze_missing_dir_raises(self):
        """Test that missing directory raises error."""
        with pytest.raises(FileNotFoundError):
            analyze_task_dir("/nonexistent/path")


class TestUpdateMetadata:
    """Tests for update_metadata_with_shape_analysis function."""
    
    def test_update_metadata(self):
        """Test updating metadata with shape analysis."""
        with tempfile.TemporaryDirectory() as tmpdir:
            task_dir = Path(tmpdir)
            meta_path = task_dir / "meta_data.json"
            
            # Create minimal metadata
            metadata = {
                "module_name": "TestModule",
                "input_shapes": [[1, 512, 1024]],
                "config": {"hidden_size": 1024},
            }
            
            with open(meta_path, "w") as f:
                json.dump(metadata, f)
            
            # Update with shape analysis
            update_metadata_with_shape_analysis(task_dir)
            
            # Check result
            with open(meta_path, "r") as f:
                updated = json.load(f)
            
            assert "shape_analysis" in updated
            assert "static_dims" in updated["shape_analysis"]
            assert "dynamic_dims" in updated["shape_analysis"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
