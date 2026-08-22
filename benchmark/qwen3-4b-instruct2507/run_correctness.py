#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark._qwen_correctness import METHOD_ORDER, METHOD_SPECS, PRINT_ORDER, build_parser, run
from llm4llm.lm_registry import get_model_path


MODEL_PATH = get_model_path('Qwen3-4B-Instruct-2507')


def main() -> None:
    parser = build_parser(
        description='Canonical Qwen3-4B-Instruct2507 patch correctness check',
        workspace_default='workspace/Qwen3-4B-Instruct-2507',
        model_path_default=MODEL_PATH,
    )
    run(parser.parse_args())


if __name__ == '__main__':
    main()
