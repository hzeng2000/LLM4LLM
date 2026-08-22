"""Task artifact serialization for extracted modules."""

from __future__ import annotations

import json
import os
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Any
import torch

from llm4llm.extractor.tracer import TracedModule, FXTracer
from llm4llm.extractor.profiler import HotspotInfo


@dataclass
class TaskMetadata:
    """Metadata for a task artifact."""
    model_name: str
    module_name: str
    kernel_id: int
    # Runtime stats
    avg_latency_ms: float
    total_time_ms: float
    call_count: int
    instance_count: int
    percentage: float
    # Input specs
    input_shapes: list[list[int]]
    input_dtypes: list[str]
    # Module config
    config: dict[str, Any]
    # Profiling info
    device: str = "cuda"
    torch_version: str = ""
    # Module location & group stats
    module_path: str = ""        # e.g., "features.10.block.0"
    group_total_pct: float = 0.0 # % of total model time for all instances of this module type
    
    def __post_init__(self):
        self.torch_version = torch.__version__
    
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskMetadata":
        return cls(**data)


class TaskSerializer:
    """Serialize extracted modules to task artifacts.
    
    Creates the standard artifact structure:
        workspace/{model_name}/{module_name}/{kernel_id}/
            ├── input_tensors.pt
            ├── meta_data.json
            └── extract_source.py
    
    Example:
        >>> serializer = TaskSerializer(workspace_dir="./workspace")
        >>> path = serializer.save_task(
        ...     traced_module=traced,
        ...     hotspot_info=hotspot,
        ...     model_name="llama3",
        ... )
    """
    
    def __init__(self, workspace_dir: str = "./workspace"):
        """Initialize the serializer.
        
        Args:
            workspace_dir: Root directory for task artifacts.
        """
        self.workspace_dir = Path(workspace_dir)
    
    def _get_task_dir(
        self,
        model_name: str,
        module_name: str,
        kernel_id: int | None = None,
    ) -> Path:
        """Get or create the task directory."""
        base_dir = self.workspace_dir / model_name / module_name
        
        if kernel_id is None:
            # Auto-increment kernel_id
            if base_dir.exists():
                existing = [
                    int(d.name) for d in base_dir.iterdir() 
                    if d.is_dir() and d.name.isdigit()
                ]
                kernel_id = max(existing, default=-1) + 1
            else:
                kernel_id = 0
        
        task_dir = base_dir / str(kernel_id)
        task_dir.mkdir(parents=True, exist_ok=True)
        return task_dir
    
    def save_task(
        self,
        traced_module: TracedModule,
        hotspot_info: HotspotInfo | None = None,
        model_name: str = "model",
        module_name: str | None = None,
        kernel_id: int | None = None,
        module_path: str = "",
        group_total_pct: float = 0.0,
    ) -> Path:
        """Save a traced module as a task artifact.
        
        Args:
            traced_module: The traced module from FXTracer.
            hotspot_info: Optional profiling information.
            model_name: Name of the model.
            module_name: Name of the module (auto-detected if not provided).
            kernel_id: Specific kernel ID (auto-incremented if not provided).
            
        Returns:
            Path to the created task directory.
        """
        # Determine module name
        if module_name is None:
            module_name = traced_module.original_module.__class__.__name__
        
        # Get task directory
        task_dir = self._get_task_dir(model_name, module_name, kernel_id)
        
        # Save input tensors
        input_path = task_dir / "input_tensors.pt"
        torch.save(traced_module.input_tensors, input_path)
        
        # Save module state dict (weights)
        state_dict_path = task_dir / "module_state.pt"
        # Clone the state dict to CPU
        state_dict = {k: v.detach().clone().cpu() for k, v in traced_module.original_module.state_dict().items()}
        torch.save(state_dict, state_dict_path)
        
        # Create and save metadata
        metadata = TaskMetadata(
            model_name=model_name,
            module_name=module_name,
            kernel_id=int(task_dir.name),
            avg_latency_ms=hotspot_info.total_time_ms / hotspot_info.call_count if hotspot_info and hotspot_info.call_count > 0 else 0.0,
            total_time_ms=hotspot_info.total_time_ms if hotspot_info else 0.0,
            call_count=hotspot_info.call_count if hotspot_info else 0,
            instance_count=hotspot_info.instance_count if hotspot_info else 1,
            percentage=hotspot_info.total_percentage if hotspot_info else 0.0,
            input_shapes=[list(inp.shape) for inp in traced_module.input_tensors if isinstance(inp, torch.Tensor)],
            input_dtypes=[str(inp.dtype) for inp in traced_module.input_tensors if isinstance(inp, torch.Tensor)],
            config=traced_module.config,
            device=str(traced_module.captured_inputs[0].device) if traced_module.captured_inputs else "cuda",
            module_path=module_path,
            group_total_pct=group_total_pct,
        )
        
        meta_path = task_dir / "meta_data.json"
        with open(meta_path, "w") as f:
            json.dump(metadata.to_dict(), f, indent=2)
        
        # Generate and save source code
        tracer = FXTracer()
        source_code = tracer.generate_source(
            traced_module,
            class_name=f"Extracted{module_name}",
        )
        
        source_path = task_dir / "extract_source.py"
        with open(source_path, "w") as f:
            f.write(source_code)
        
        # Generate test script
        self._generate_test_script(task_dir, module_name, traced_module)
        
        return task_dir
    
    def _generate_test_script(
        self, 
        task_dir: Path, 
        module_name: str,
        traced_module: TracedModule,
    ) -> None:
        """Generate a standalone test script for FX-traced modules."""
        test_script = f'''#!/usr/bin/env python3
"""Test script for {module_name}.

This script loads the extracted module and runs inference
with the captured test inputs to verify correctness.

Usage:
    python test_module.py [--device cuda|cpu]
"""

import torch
import json
import argparse
import sys
from pathlib import Path

# Get the directory containing this script
SCRIPT_DIR = Path(__file__).parent

# Add parent directory to path to import generated module
sys.path.insert(0, str(SCRIPT_DIR))


def load_inputs(device: str = "cuda"):
    """Load captured input tensors."""
    inputs = torch.load(SCRIPT_DIR / "input_tensors.pt", map_location=device, weights_only=True)
    return inputs

def load_metadata():
    """Load module metadata."""
    with open(SCRIPT_DIR / "meta_data.json") as f:
        return json.load(f)


def load_module(device: str = "cuda"):
    """Load the extracted module with saved weights.
    
    This imports the generated extract_source.py module and loads
    the saved state dict from module_state.pt.
    """
    # Import the generated module
    from extract_source import Extracted{module_name}
    
    module = Extracted{module_name}()
    
    # Load saved weights
    state_dict_path = SCRIPT_DIR / "module_state.pt"
    if state_dict_path.exists():
        state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=True)
        
        # Infer dtype from saved weights
        dtype = None
        for v in state_dict.values():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                dtype = v.dtype
                break
        
        # Convert module to correct dtype before loading state dict
        if dtype is not None:
            module = module.to(dtype)
        
        module.load_state_dict(state_dict, strict=False)
    
    module.to(device)
    module.eval()
    
    return module


def run_inference(module, inputs, device: str = "cuda"):
    """Run inference with the module."""
    # Handle different input formats
    if isinstance(inputs, dict):
        inputs = {{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}}
        with torch.no_grad():
            output = module(**inputs)
    elif isinstance(inputs, (list, tuple)):
        inputs = tuple(x.to(device) if isinstance(x, torch.Tensor) else x for x in inputs)
        with torch.no_grad():
            output = module(*inputs)
    else:
        inputs = inputs.to(device) if isinstance(inputs, torch.Tensor) else inputs
        with torch.no_grad():
            output = module(inputs)
    
    return output


def main():
    parser = argparse.ArgumentParser(description="Test {module_name} module")
    parser.add_argument("--device", type=str, default="cuda", help="Device to run on")
    args = parser.parse_args()
    
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"
    
    print(f"Loading {module_name} module...")
    module = load_module(device)
    print(f"  Module loaded successfully")
    
    print(f"\\nLoading test inputs...")
    inputs = load_inputs(device)
    print(f"  Input type: {{type(inputs)}}")
    if isinstance(inputs, (list, tuple)):
        for i, inp in enumerate(inputs):
            if isinstance(inp, torch.Tensor):
                print(f"    Input[{{i}}]: shape={{list(inp.shape)}}, dtype={{inp.dtype}}")
    
    print(f"\\nRunning inference...")
    output = run_inference(module, inputs, device)
    
    if isinstance(output, torch.Tensor):
        print(f"  Output shape: {{list(output.shape)}}")
        print(f"  Output dtype: {{output.dtype}}")
        print(f"  Output range: [{{output.min().item():.4f}}, {{output.max().item():.4f}}]")
    elif isinstance(output, tuple):
        for i, o in enumerate(output):
            if isinstance(o, torch.Tensor):
                print(f"  Output[{{i}}]: shape={{list(o.shape)}}, dtype={{o.dtype}}")
    
    print("\\nTest complete!")


if __name__ == "__main__":
    main()
'''
        
        with open(task_dir / "test_module.py", "w") as f:
            f.write(test_script)
    
    def load_task(self, task_dir: str | Path) -> dict[str, Any]:
        """Load a task artifact.
        
        Args:
            task_dir: Path to the task directory.
            
        Returns:
            Dictionary containing:
                - input_tensors: List of input tensors
                - metadata: TaskMetadata object
                - source_code: String of the extracted source
        """
        task_dir = Path(task_dir)
        
        # Load input tensors
        input_path = task_dir / "input_tensors.pt"
        input_tensors = torch.load(input_path, map_location="cpu", weights_only=True)
        
        # Load metadata
        meta_path = task_dir / "meta_data.json"
        with open(meta_path, "r") as f:
            metadata_dict = json.load(f)
        metadata = TaskMetadata.from_dict(metadata_dict)
        
        # Load source code
        source_path = task_dir / "extract_source.py"
        with open(source_path, "r") as f:
            source_code = f.read()
        
        return {
            "input_tensors": input_tensors,
            "metadata": metadata,
            "source_code": source_code,
            "task_dir": task_dir,
        }
    
    def list_tasks(self, model_name: str | None = None) -> list[Path]:
        """List all task directories.
        
        Args:
            model_name: Optional filter by model name.
            
        Returns:
            List of task directory paths.
        """
        tasks = []
        
        if model_name:
            model_dir = self.workspace_dir / model_name
            if model_dir.exists():
                for module_dir in model_dir.iterdir():
                    if module_dir.is_dir():
                        for kernel_dir in module_dir.iterdir():
                            if kernel_dir.is_dir() and kernel_dir.name.isdigit():
                                tasks.append(kernel_dir)
        else:
            if self.workspace_dir.exists():
                for model_dir in self.workspace_dir.iterdir():
                    if model_dir.is_dir():
                        tasks.extend(self.list_tasks(model_dir.name))
        
        return sorted(tasks)
