#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark._llama_correctness import build_parser, run
from llm4llm.lm_registry import get_model_path


MODEL_PATH = get_model_path("Llama-2-13b-hf")


def main() -> None:
    parser = build_parser(
        description="Canonical Llama-2-13B patch correctness check",
        workspace_default="workspace/Llama-2-13b-hf",
        model_path_default=MODEL_PATH,
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
