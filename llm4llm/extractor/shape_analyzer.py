"""Shape Analyzer for Dynamic Dimension Detection.

This module analyzes tensor shapes to identify static vs dynamic dimensions,
which is crucial for:
1. Generating appropriate benchmark configurations
2. Guiding kernel optimization strategies
3. Supporting different inference scenarios (prefill vs decode)

Common LLM patterns:
- [batch_size, seq_len, hidden_size]: batch_size and seq_len are dynamic
- [batch_size, num_heads, seq_len, head_dim]: similarly dynamic
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional


@dataclass
class DimensionInfo:
    """Information about a single dimension."""
    name: str  # e.g., "batch_size", "seq_len", "hidden_size"
    is_dynamic: bool
    observed_values: list[int] = field(default_factory=list)
    suggested_range: tuple[int, int] | None = None
    
    @property
    def min_observed(self) -> int | None:
        return min(self.observed_values) if self.observed_values else None
    
    @property
    def max_observed(self) -> int | None:
        return max(self.observed_values) if self.observed_values else None


@dataclass
class ShapeAnalysis:
    """Complete shape analysis result for a kernel.
    
    Attributes:
        static_dims: Dimensions that remain constant (e.g., hidden_size=896)
        dynamic_dims: Dimensions that can vary (e.g., batch_size, seq_len)
        dim_patterns: Mapping from dimension index to semantic name
        benchmark_configs: Suggested benchmark configurations
    """
    static_dims: dict[str, int] = field(default_factory=dict)
    dynamic_dims: dict[str, DimensionInfo] = field(default_factory=dict)
    dim_patterns: dict[int, str] = field(default_factory=dict)  # dim_idx -> name
    benchmark_configs: list[dict[str, int]] = field(default_factory=list)
    
    # Module context
    module_type: str = ""
    input_shapes: list[list[int]] = field(default_factory=list)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "static_dims": self.static_dims,
            "dynamic_dims": {
                name: {
                    "observed": info.observed_values,
                    "range": list(info.suggested_range) if info.suggested_range else None,
                    "is_dynamic": info.is_dynamic,
                }
                for name, info in self.dynamic_dims.items()
            },
            "dim_patterns": {str(k): v for k, v in self.dim_patterns.items()},
            "benchmark_configs": self.benchmark_configs,
        }


# Common dimension patterns for LLM modules
LLM_DIMENSION_PATTERNS = {
    # Typical LLM hidden states: [batch, seq, hidden]
    "Qwen2MLP": {
        0: "batch_size",
        1: "seq_len",
        2: "hidden_size",
    },
    "Qwen2RMSNorm": {
        0: "batch_size",
        1: "seq_len",
        2: "hidden_size",
    },
    "Qwen2Attention": {
        0: "batch_size",
        1: "seq_len",
        2: "hidden_size",
    },
    "Qwen2_5OmniAttention": {
        0: "batch_size",
        1: "seq_len",
        2: "hidden_size",
    },
    # DiT models
    "DiTAttention": {
        0: "batch_size",
        1: "seq_len",
        2: "hidden_size",
    },
    "DiTMLP": {
        0: "batch_size",
        1: "seq_len",
        2: "hidden_size",
    },
    # Activation functions
    "SiLUActivation": {
        0: "batch_size",
        1: "seq_len",
        2: "hidden_size",
    },
    # Generic Linear
    "Linear": {
        -1: "hidden_size",  # Last dim is always hidden
    },
}

# Dimensions that are typically static
STATIC_DIMENSION_NAMES = {
    "hidden_size",
    "intermediate_size",
    "num_heads",
    "head_dim",
    "embed_dim",
    "num_key_value_heads",
}

# Dimensions that are typically dynamic
DYNAMIC_DIMENSION_NAMES = {
    "batch_size",
    "seq_len",
    "sequence_length",
    "num_tokens",
}

# Default ranges for dynamic dimensions
DEFAULT_RANGES = {
    "batch_size": (1, 32),
    "seq_len": (1, 4096),
    "sequence_length": (1, 4096),
    "num_tokens": (1, 8192),
}


class ShapeAnalyzer:
    """Analyzer for detecting static vs dynamic tensor dimensions.
    
    Example:
        >>> analyzer = ShapeAnalyzer()
        >>> analysis = analyzer.analyze_from_profile("workspace/model/profile_data.json", "Qwen2MLP")
        >>> print(analysis.static_dims)  # {'hidden_size': 896}
        >>> print(analysis.dynamic_dims)  # {'batch_size': DimensionInfo(...), 'seq_len': ...}
    """
    
    def __init__(
        self,
        custom_patterns: dict[str, dict[int, str]] | None = None,
    ):
        """Initialize the shape analyzer.
        
        Args:
            custom_patterns: Additional module-specific dimension patterns.
        """
        self.patterns = {**LLM_DIMENSION_PATTERNS}
        if custom_patterns:
            self.patterns.update(custom_patterns)
    
    def analyze_from_profile(
        self,
        profile_path: str | Path,
        module_type: str,
    ) -> ShapeAnalysis:
        """Analyze shapes from profile data for a specific module type.
        
        Args:
            profile_path: Path to profile_data.json.
            module_type: Module type to analyze (e.g., "Qwen2MLP").
            
        Returns:
            ShapeAnalysis with dimension classification.
        """
        profile_path = Path(profile_path)
        
        with open(profile_path, "r") as f:
            profile_data = json.load(f)
        
        # Collect all observed shapes for this module type
        observed_shapes = []
        
        for hotspot in profile_data.get("hotspots", []):
            if hotspot.get("module_type") == module_type:
                shape_str = hotspot.get("shape", "")
                shapes = self._parse_shape_string(shape_str)
                observed_shapes.extend(shapes)
        
        return self.analyze_shapes(observed_shapes, module_type)
    
    def analyze_from_metadata(
        self,
        meta_path: str | Path,
    ) -> ShapeAnalysis:
        """Analyze shapes from meta_data.json.
        
        Args:
            meta_path: Path to meta_data.json.
            
        Returns:
            ShapeAnalysis with dimension classification.
        """
        meta_path = Path(meta_path)
        
        with open(meta_path, "r") as f:
            metadata = json.load(f)
        
        module_type = metadata.get("module_name", "")
        input_shapes = metadata.get("input_shapes", [])
        config = metadata.get("config", {})
        
        analysis = self.analyze_shapes(input_shapes, module_type)
        
        # Enhance with config values (these are typically static)
        for key, value in config.items():
            if isinstance(value, int):
                analysis.static_dims[key] = value
        
        return analysis
    
    def analyze_shapes(
        self,
        shapes: list[list[int]],
        module_type: str = "",
    ) -> ShapeAnalysis:
        """Analyze a list of observed shapes.
        
        Args:
            shapes: List of shape tuples/lists.
            module_type: Module type for pattern matching.
            
        Returns:
            ShapeAnalysis result.
        """
        analysis = ShapeAnalysis(module_type=module_type, input_shapes=shapes)
        
        if not shapes:
            return analysis
        
        # Get dimension patterns for this module type
        dim_pattern = self.patterns.get(module_type, {})
        
        # Analyze each dimension
        num_dims = len(shapes[0]) if shapes else 0
        
        for dim_idx in range(num_dims):
            # Collect all values for this dimension
            dim_values = [s[dim_idx] for s in shapes if len(s) > dim_idx]
            
            if not dim_values:
                continue
            
            # Determine dimension name
            dim_name = dim_pattern.get(dim_idx)
            if dim_name is None:
                # Try negative indexing
                dim_name = dim_pattern.get(dim_idx - num_dims)
            if dim_name is None:
                # Use generic name
                dim_name = f"dim_{dim_idx}"
            
            analysis.dim_patterns[dim_idx] = dim_name
            
            # Check if dimension is dynamic
            unique_values = set(dim_values)
            is_dynamic = self._is_dimension_dynamic(dim_name, unique_values)
            
            if is_dynamic:
                dim_info = DimensionInfo(
                    name=dim_name,
                    is_dynamic=True,
                    observed_values=sorted(unique_values),
                    suggested_range=self._get_suggested_range(dim_name, unique_values),
                )
                analysis.dynamic_dims[dim_name] = dim_info
            else:
                # Static dimension - use the observed value
                analysis.static_dims[dim_name] = dim_values[0]
        
        # Generate benchmark configurations
        analysis.benchmark_configs = self._generate_benchmark_configs(analysis)
        
        return analysis
    
    def _parse_shape_string(self, shape_str: str) -> list[list[int]]:
        """Parse a shape string like '((1, 14978, 896)) -> (1, 14978, 896)'.
        
        Returns list of input shapes.
        """
        shapes = []
        
        # Extract all tuples from the input side (before ->)
        if "->" in shape_str:
            input_part = shape_str.split("->")[0]
        else:
            input_part = shape_str
        
        # Find all numeric tuples
        pattern = r"\(([0-9,\s]+)\)"
        matches = re.findall(pattern, input_part)
        
        for match in matches:
            try:
                dims = [int(x.strip()) for x in match.split(",") if x.strip()]
                if dims:
                    shapes.append(dims)
            except ValueError:
                continue
        
        return shapes
    
    def _is_dimension_dynamic(
        self,
        dim_name: str,
        observed_values: set[int],
    ) -> bool:
        """Determine if a dimension is dynamic.
        
        A dimension is considered dynamic if:
        1. Its name is in DYNAMIC_DIMENSION_NAMES, OR
        2. Multiple different values were observed, OR
        3. Its name is NOT in STATIC_DIMENSION_NAMES and value is small (likely batch/seq)
        """
        # Explicit dynamic dimensions
        if dim_name in DYNAMIC_DIMENSION_NAMES:
            return True
        
        # Explicit static dimensions
        if dim_name in STATIC_DIMENSION_NAMES:
            return False
        
        # Multiple values observed -> dynamic
        if len(observed_values) > 1:
            return True
        
        # Heuristic: small values are often dynamic (batch, seq)
        # Large values are often static (hidden, intermediate)
        value = next(iter(observed_values))
        if value < 64:
            return True
        
        return False
    
    def _get_suggested_range(
        self,
        dim_name: str,
        observed_values: set[int],
    ) -> tuple[int, int]:
        """Get suggested range for a dynamic dimension."""
        # Use default range if available
        if dim_name in DEFAULT_RANGES:
            return DEFAULT_RANGES[dim_name]
        
        # Otherwise, extend from observed values
        min_val = min(observed_values)
        max_val = max(observed_values)
        
        # Extend range conservatively
        return (min(1, min_val), max(max_val * 2, 4096))
    
    def _generate_benchmark_configs(
        self,
        analysis: ShapeAnalysis,
    ) -> list[dict[str, int]]:
        """Generate benchmark configurations for different scenarios.
        
        Generates configs for:
        - Prefill: large seq_len (e.g., 512, 2048)
        - Decode: small seq_len (1), variable batch
        - Edge cases: min/max values
        """
        configs = []
        
        # Base config: all static dims + default dynamic dims
        base_config = dict(analysis.static_dims)
        
        # Get dynamic dim info
        batch_info = analysis.dynamic_dims.get("batch_size")
        seq_info = analysis.dynamic_dims.get("seq_len")
        
        # Config 1: Decode scenario (batch=1, seq=1)
        config1 = dict(base_config)
        if batch_info:
            config1["batch_size"] = 1
        if seq_info:
            config1["seq_len"] = 1
        configs.append({"name": "decode_single", **config1})
        
        # Config 2: Prefill scenario (batch=1, seq=512)
        config2 = dict(base_config)
        if batch_info:
            config2["batch_size"] = 1
        if seq_info:
            config2["seq_len"] = 512
        configs.append({"name": "prefill_short", **config2})
        
        # Config 3: Prefill long (batch=1, seq=2048)
        config3 = dict(base_config)
        if batch_info:
            config3["batch_size"] = 1
        if seq_info:
            config3["seq_len"] = 2048
        configs.append({"name": "prefill_long", **config3})
        
        # Config 4: Batch decode (batch=8, seq=1)
        config4 = dict(base_config)
        if batch_info:
            config4["batch_size"] = 8
        if seq_info:
            config4["seq_len"] = 1
        configs.append({"name": "decode_batch", **config4})
        
        # Config 5: Observed values (if available)
        if analysis.input_shapes:
            observed = dict(base_config)
            for dim_idx, dim_name in analysis.dim_patterns.items():
                if dim_idx < len(analysis.input_shapes[0]):
                    observed[dim_name] = analysis.input_shapes[0][dim_idx]
            configs.append({"name": "observed", **observed})
        
        return configs


def analyze_task_dir(task_dir: str | Path) -> ShapeAnalysis:
    """Convenience function to analyze a task directory.
    
    Args:
        task_dir: Path to task artifact directory.
        
    Returns:
        ShapeAnalysis result.
    """
    task_dir = Path(task_dir)
    meta_path = task_dir / "meta_data.json"
    
    if not meta_path.exists():
        raise FileNotFoundError(f"meta_data.json not found in {task_dir}")
    
    analyzer = ShapeAnalyzer()
    analysis = analyzer.analyze_from_metadata(meta_path)
    
    # Try to get more info from parent profile if available
    profile_path = task_dir.parent.parent / "profile_data.json"
    if profile_path.exists() and analysis.module_type:
        profile_analysis = analyzer.analyze_from_profile(
            profile_path, analysis.module_type
        )
        # Merge observed shapes
        analysis.input_shapes.extend(profile_analysis.input_shapes)
        # Update dynamic dims with more observations
        for name, info in profile_analysis.dynamic_dims.items():
            if name in analysis.dynamic_dims:
                analysis.dynamic_dims[name].observed_values.extend(info.observed_values)
                analysis.dynamic_dims[name].observed_values = sorted(
                    set(analysis.dynamic_dims[name].observed_values)
                )
    
    return analysis


def update_metadata_with_shape_analysis(
    task_dir: str | Path,
    analysis: ShapeAnalysis | None = None,
) -> None:
    """Update meta_data.json with shape analysis.
    
    Args:
        task_dir: Path to task artifact directory.
        analysis: Optional pre-computed analysis. If None, will compute.
    """
    task_dir = Path(task_dir)
    meta_path = task_dir / "meta_data.json"
    
    if analysis is None:
        analysis = analyze_task_dir(task_dir)
    
    # Load existing metadata
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    
    # Add shape analysis
    metadata["shape_analysis"] = analysis.to_dict()
    
    # Write back
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    # Demo: analyze Qwen2MLP
    import sys
    
    if len(sys.argv) > 1:
        task_dir = Path(sys.argv[1])
    else:
        task_dir = Path("workspace/Qwen2.5_Omni_3B/Qwen2MLP/0")
    
    if task_dir.exists():
        print(f"Analyzing: {task_dir}")
        analysis = analyze_task_dir(task_dir)
        
        print(f"\nModule: {analysis.module_type}")
        print(f"\nStatic Dimensions:")
        for name, value in analysis.static_dims.items():
            print(f"  {name}: {value}")
        
        print(f"\nDynamic Dimensions:")
        for name, info in analysis.dynamic_dims.items():
            print(f"  {name}:")
            print(f"    observed: {info.observed_values}")
            print(f"    range: {info.suggested_range}")
        
        print(f"\nDimension Patterns:")
        for idx, name in analysis.dim_patterns.items():
            print(f"  dim_{idx}: {name}")
        
        print(f"\nBenchmark Configs:")
        for config in analysis.benchmark_configs:
            print(f"  {config}")
    else:
        print(f"Task directory not found: {task_dir}")
        print("Usage: python shape_analyzer.py [task_dir]")
