# RecurrentGemma-9B E2E Benchmark

This benchmark is the canonical full-model end-to-end entrypoint for the
`recurrentgemma-9b` case.

## Methods

- `Eager`: raw eager `model.generate(...)`
- `Ours`: eager model patched from the current workspace

Current variant matrix:

- `baseline/eager`
- `patched/eager`

## Typical usage

**First run (full benchmark):**

```bash
.venv/bin/python benchmark/recurrentgemma-9b/run_e2e.py \
  --workspace workspace/recurrentgemma-9b \
  --prefill-lens 32 64 128 256 512 \
  --decode-steps 1 4 8 16 32 \
  --warmup 2 \
  --runs 5
```

**Rebuild report from existing worker results:**

```bash
.venv/bin/python benchmark/recurrentgemma-9b/run_e2e.py \
  --workspace workspace/recurrentgemma-9b \
  --rebuild-from-workers
```

Correctness check for patched generation:

```bash
.venv/bin/python benchmark/recurrentgemma-9b/run_correctness.py \
  --workspace workspace/recurrentgemma-9b \
  --max-new-tokens 32
```

## Outputs

All outputs are written under `<workspace>/benchmark/full_patch/`:

- `recurrentgemma_e2e_report.md`
- `recurrentgemma_e2e_results.csv`
- `worker_runs_recurrentgemma/`

To backfill the canonical files from existing worker JSON without rerunning the benchmark workers, use `--rebuild-from-workers` (see "Typical usage" above).

## Requirements

- CUDA GPU
- `.venv` with project dependencies installed
- a workspace produced by the current extraction / optimization flow
- local model weights configured in `.env` via `LLM4LLM_MODEL_RECURRENTGEMMA_9B`
