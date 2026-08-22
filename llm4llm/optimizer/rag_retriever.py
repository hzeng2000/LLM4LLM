"""RAG Retriever for Triton Kernel Examples.

Retrieves relevant Triton implementation examples based on operation type.
This is a simple keyword-based retriever for now - can be extended with
embeddings for more semantic matching.

Knowledge base structure:
    llm4llm/knowledge_base/
    └── triton_kernels/
        ├── rmsnorm.py    # Type: LayerNorm, RMSNorm
        ├── softmax.py    # Type: Activation, Softmax
        ├── silu.py       # Type: Activation, SiLU
        └── matmul.py     # Type: MatMul, Linear
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class RAGConfig:
    """Configuration for RAG retrieval.
    
    Attributes:
        knowledge_base_dir: Path to knowledge base directory.
        enabled: Whether RAG is enabled.
        top_k: Number of examples to retrieve.
        include_full_code: Whether to include full code or just key parts.
    """
    knowledge_base_dir: Path | None = None
    enabled: bool = True
    top_k: int = 3
    include_full_code: bool = True
    
    def __post_init__(self):
        if self.knowledge_base_dir is None:
            # Default to package knowledge base
            self.knowledge_base_dir = Path(__file__).parent.parent / "knowledge_base"


# =============================================================================
# Knowledge Base Entry
# =============================================================================

@dataclass
class KernelExample:
    """A Triton kernel example from the knowledge base.
    
    Attributes:
        path: Path to the source file.
        name: Kernel name (from filename).
        types: List of operation types this kernel implements.
        description: Short description from docstring.
        code: Full source code.
        relevance_score: Matching score (higher = more relevant).
    """
    path: Path
    name: str
    types: list[str]
    description: str
    code: str
    relevance_score: float = 0.0
    
    def to_prompt_context(self, include_full_code: bool = True) -> str:
        """Format for inclusion in LLM prompt."""
        if include_full_code:
            return f"""### {self.name} ({', '.join(self.types)})
{self.description}

```python
{self.code}
```"""
        else:
            # Extract just the kernel function
            return f"""### {self.name} ({', '.join(self.types)})
{self.description}

Key implementation pattern from this kernel."""


# =============================================================================
# Retriever
# =============================================================================

class TritonRAGRetriever:
    """Retrieves relevant Triton kernel examples from knowledge base.
    
    Example:
        >>> retriever = TritonRAGRetriever()
        >>> examples = retriever.retrieve("RMSNorm", top_k=2)
        >>> for ex in examples:
        ...     print(f"{ex.name}: {ex.types}")
    """
    
    def __init__(self, config: RAGConfig | None = None):
        """Initialize the retriever.
        
        Args:
            config: RAG configuration. Uses defaults if None.
        """
        self.config = config or RAGConfig()
        self._examples: list[KernelExample] | None = None
    
    @property
    def examples(self) -> list[KernelExample]:
        """Lazy-load examples from knowledge base."""
        if self._examples is None:
            self._examples = self._load_knowledge_base()
        return self._examples
    
    def _load_knowledge_base(self) -> list[KernelExample]:
        """Load all kernel examples from knowledge base."""
        examples = []
        
        kb_dir = self.config.knowledge_base_dir
        if not kb_dir.exists():
            return examples
        
        # Find all Python files in triton_kernels directory
        triton_dir = kb_dir / "triton_kernels"
        if not triton_dir.exists():
            return examples
        
        for py_file in triton_dir.glob("*.py"):
            if py_file.name.startswith("_"):
                continue
            
            try:
                example = self._parse_kernel_file(py_file)
                if example:
                    examples.append(example)
            except Exception as e:
                print(f"Warning: Failed to parse {py_file}: {e}")
        
        return examples
    
    def _parse_kernel_file(self, path: Path) -> KernelExample | None:
        """Parse a kernel file to extract metadata."""
        code = path.read_text()
        
        # Extract docstring
        docstring_match = re.match(r'"""(.+?)"""', code, re.DOTALL)
        if not docstring_match:
            return None
        
        docstring = docstring_match.group(1).strip()
        
        # Parse Type: line
        types = []
        type_match = re.search(r'^Type:\s*(.+)$', docstring, re.MULTILINE)
        if type_match:
            types = [t.strip() for t in type_match.group(1).split(",")]
        
        # Parse Description: line
        description = ""
        desc_match = re.search(r'^Description:\s*(.+)$', docstring, re.MULTILINE)
        if desc_match:
            description = desc_match.group(1).strip()
        
        return KernelExample(
            path=path,
            name=path.stem,
            types=types,
            description=description,
            code=code,
        )
    
    def retrieve(
        self,
        query: str,
        operation_type: str | None = None,
        top_k: int | None = None,
    ) -> list[KernelExample]:
        """Retrieve relevant kernel examples.
        
        Args:
            query: Query string (e.g., module name, description).
            operation_type: Explicit operation type to match.
            top_k: Number of results to return.
            
        Returns:
            List of relevant KernelExample objects, sorted by relevance.
        """
        if not self.config.enabled:
            return []
        
        top_k = top_k or self.config.top_k
        
        # Normalize query
        query_lower = query.lower()
        
        # Score each example
        scored_examples = []
        for example in self.examples:
            score = self._compute_relevance(example, query_lower, operation_type)
            if score > 0:
                example.relevance_score = score
                scored_examples.append(example)
        
        # Sort by relevance and return top_k
        scored_examples.sort(key=lambda x: x.relevance_score, reverse=True)
        return scored_examples[:top_k]
    
    def _compute_relevance(
        self,
        example: KernelExample,
        query: str,
        operation_type: str | None,
    ) -> float:
        """Compute relevance score for an example."""
        score = 0.0
        
        # Check type match
        if operation_type:
            op_lower = operation_type.lower()
            for t in example.types:
                if op_lower in t.lower() or t.lower() in op_lower:
                    score += 10.0  # High weight for type match
        
        # Check query keywords
        query_words = query.lower().split()
        for word in query_words:
            # Match in types
            for t in example.types:
                if word in t.lower():
                    score += 5.0
            
            # Match in name
            if word in example.name.lower():
                score += 3.0
            
            # Match in description
            if word in example.description.lower():
                score += 1.0
        
        # Boost for common patterns
        pattern_boosts = {
            # Normalization
            "norm": ["rmsnorm", "layernorm", "batchnorm", "fused_add_norm"],
            "layernorm": ["layernorm", "fused_add_norm"],
            "batchnorm": ["batchnorm"],
            "rmsnorm": ["rmsnorm", "fused_add_norm"],
            "groupnorm": ["layernorm"],  # Similar pattern
            
            # Activations
            "softmax": ["softmax"],
            "silu": ["silu", "mish"],
            "gelu": ["gelu"],
            "tanh": ["tanh", "mish"],
            "sigmoid": ["silu"],  # SiLU uses sigmoid
            "mish": ["mish"],
            "hardswish": ["hardswish"],
            "hardsigmoid": ["hardswish"],
            "hardtanh": ["hardswish"],
            "relu": ["hardswish"],  # Similar clamping pattern
            "activation": ["silu", "gelu", "tanh", "mish", "hardswish", "softmax"],
            
            # Linear/matmul
            "mlp": ["silu", "matmul"],
            "attention": ["softmax", "matmul"],
            "linear": ["matmul"],
            "gemm": ["matmul"],
            
            # Fused patterns
            "fused": ["fused_add_norm", "silu"],
            "residual": ["fused_add_norm"],
        }
        
        for pattern, boost_names in pattern_boosts.items():
            if pattern in query:
                for name in boost_names:
                    if name in example.name.lower():
                        score += 2.0
        
        return score
    
    def get_context_for_prompt(
        self,
        query: str,
        operation_type: str | None = None,
        backend: str = "triton",
    ) -> str:
        """Get formatted RAG context for LLM prompt.
        
        Args:
            query: Query string.
            operation_type: Explicit operation type.
            backend: Target backend for API reference ('triton', 'cuda', 'tilelang').
            
        Returns:
            Formatted string with relevant examples and API reference.
        """
        parts = []
        
        # Add API reference for the backend
        api_ref = self._load_api_reference(backend)
        if api_ref:
            parts.append(api_ref)
            parts.append("")
        
        # Add kernel examples
        examples = self.retrieve(query, operation_type)
        
        if examples and backend.lower() == "triton":
            parts.append("## Reference Triton Implementations\n")
            parts.append("The following are similar Triton kernel implementations for reference:\n")
            
            for example in examples:
                parts.append(example.to_prompt_context(self.config.include_full_code))
                parts.append("")
        
        return "\n".join(parts)
    
    def _load_api_reference(self, backend: str) -> str:
        """Load API reference for a backend.
        
        Args:
            backend: Backend name ('triton', 'cuda', 'tilelang').
            
        Returns:
            API reference content or empty string.
        """
        kb_dir = self.config.knowledge_base_dir
        
        ref_files = {
            "triton": "triton_api_reference.md",
            "cuda": "cuda_api_reference.md",
            "tilelang": "tilelang_api_reference.md",
        }
        
        ref_file = ref_files.get(backend.lower())
        if not ref_file:
            return ""
        
        ref_path = kb_dir / ref_file
        if not ref_path.exists():
            return ""
        
        try:
            content = ref_path.read_text()
            # Only include the "Common Pitfalls" section to keep prompt size reasonable
            if "## Common Pitfalls" in content:
                # Extract from start to end of Common Pitfalls section
                lines = content.split("\n")
                result_lines = []
                in_section = False
                for line in lines:
                    if "## Common Pitfalls" in line:
                        in_section = True
                    elif in_section and line.startswith("## ") and "Common Pitfalls" not in line:
                        break  # Stop at next section
                    if in_section or line.startswith("# "):
                        result_lines.append(line)
                return "\n".join(result_lines[:50])  # Limit lines
            return content[:2000]  # Fallback: first 2000 chars
        except Exception:
            return ""


# =============================================================================
# Convenience Functions
# =============================================================================

_global_retriever: TritonRAGRetriever | None = None


def get_retriever() -> TritonRAGRetriever:
    """Get global retriever instance."""
    global _global_retriever
    if _global_retriever is None:
        _global_retriever = TritonRAGRetriever()
    return _global_retriever


def retrieve_examples(
    query: str,
    operation_type: str | None = None,
    top_k: int = 3,
) -> list[KernelExample]:
    """Convenience function to retrieve examples."""
    return get_retriever().retrieve(query, operation_type, top_k)


def get_rag_context(
    module_name: str,
    pytorch_code: str = "",
    backend: str = "triton",
) -> str:
    """Get RAG context for a translation task.
    
    Args:
        module_name: Name of the module being translated.
        pytorch_code: Optional PyTorch source for more context.
        backend: Target backend ('triton', 'cuda', 'tilelang').
        
    Returns:
        Formatted RAG context string.
    """
    # Build query from module name and code hints
    query = module_name.lower()
    
    # Extract operation hints from code
    code_lower = pytorch_code.lower()
    
    # Normalization patterns
    if "rmsnorm" in code_lower or "rms_norm" in code_lower:
        query += " rmsnorm"
    if "layernorm" in code_lower or "layer_norm" in code_lower:
        query += " layernorm"
    if "batchnorm" in code_lower or "batch_norm" in code_lower:
        query += " batchnorm"
    if "groupnorm" in code_lower or "group_norm" in code_lower:
        query += " layernorm"  # Similar pattern
    
    # Activation patterns
    if "softmax" in code_lower:
        query += " softmax"
    if "silu" in code_lower or "swish" in code_lower:
        query += " silu"
    if "gelu" in code_lower:
        query += " gelu"
    if "tanh" in code_lower:
        query += " tanh"
    if "sigmoid" in code_lower:
        query += " silu"  # Similar pattern (uses sigmoid)
    if "mish" in code_lower:
        query += " mish"
    if "hardswish" in code_lower or "hard_swish" in code_lower:
        query += " hardswish"
    if "hardsigmoid" in code_lower or "hard_sigmoid" in code_lower:
        query += " hardswish"
    if "hardtanh" in code_lower or "hard_tanh" in code_lower:
        query += " hardswish"
    if "relu" in code_lower:
        query += " hardswish"  # Similar clamping pattern
    
    # Linear/matmul patterns
    if "linear" in code_lower or "matmul" in code_lower:
        query += " linear matmul"
    if "mlp" in code_lower:
        query += " mlp silu matmul"
    if "attention" in code_lower:
        query += " attention softmax matmul"
    
    return get_retriever().get_context_for_prompt(query, backend=backend)


if __name__ == "__main__":
    # Test retrieval
    retriever = TritonRAGRetriever()
    
    print("Loaded examples:")
    for ex in retriever.examples:
        print(f"  {ex.name}: {ex.types}")
    
    print("\nQuery: 'RMSNorm layer normalization'")
    results = retriever.retrieve("RMSNorm layer normalization")
    for r in results:
        print(f"  {r.name} (score={r.relevance_score})")
    
    print("\nQuery: 'MLP gate up down'")
    results = retriever.retrieve("MLP gate up down")
    for r in results:
        print(f"  {r.name} (score={r.relevance_score})")
    
    print("\nRAG context for Qwen2MLP:")
    context = get_rag_context("Qwen2MLP", "gate_proj, up_proj, down_proj, silu activation")
    print(context[:500] + "..." if len(context) > 500 else context)
