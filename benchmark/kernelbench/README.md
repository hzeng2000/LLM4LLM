# KernelBench Integration (LLM4LLM)

This folder contains KernelBench-specific entrypoints that use LLM4LLM's
`KernelOptimizationAgent` to tune and evaluate KernelBench problems.

## Prerequisites

- A GPU machine with PyTorch + CUDA working.
- KernelBench available as Python module `src` (either option works):
  - `uv pip install -e third_party/KernelBench`
  - `cd third_party/KernelBench && pip install -e .`

---

## File Overview

| File | Purpose |
|------|---------|
| `tune_file.py` | Tune a **single** KernelBench problem file |
| `tune_level.py` | Tune an **entire level** (level1/2/3) of KernelBench |
| `eval_from_generations.py` | Re-evaluate saved kernels using KernelBench |
| `sol_benchmark.py` | **GPU calibration**: measure actual TFLOPS & memory bandwidth |
| `kernel_analyzer.py` | Analyze kernel FLOPs/memory for SOL estimation |
| `compute_sol.py` | Batch compute SOL for all kernels in a level |
| `_common.py` | Shared utilities (path helpers, JSON I/O, etc.) |

---

## Kernel Tuning

### Tune Single Problem

```bash
python benchmark/kernelbench/tune_file.py \
  --file third_party/KernelBench/KernelBench/level2/33_Gemm_Scale_BatchNorm.py \
  --backend triton
```

### Tune Entire Level

```bash
python benchmark/kernelbench/tune_level.py \
  --level 2 \
  --backend triton \
  --baseline-dir third_party/KernelBench/results/timing/A100-SXM4-80GB
```

### Configure Iterative Search

```bash
python benchmark/kernelbench/tune_level.py \
  --level 2 \
  --max-iterations 5
```

Artifacts are written to `benchmark/kernelbench/runs/<run_name>/...` and keep **all attempts**, split into `candidates/success/` and `candidates/failed/`.

---

## Speed-of-Light (SOL) Estimation

Calculate theoretical performance limits for kernels based on empirical GPU measurements.

### Step 1: GPU Calibration (one-time)

```bash
python benchmark/kernelbench/sol_benchmark.py --calibrate
```

This measures:
- **Compute TFLOPS** via GEMM (FP32/FP16/BF16)
- **Memory Bandwidth** via tensor copy

Results saved to `~/.cache/llm4llm/gpu_calibration_<gpu_name>.json`.

### Step 2: Analyze Single Kernel

```bash
python benchmark/kernelbench/kernel_analyzer.py \
  third_party/KernelBench/KernelBench/level2/12_Gemm_Multiply_LeakyReLU.py \
  --use-calibration
```

Output:
```
Problem: 12_Gemm_Multiply_LeakyReLU
Operations: Linear(8192, 8192), LeakyReLU, element_multiply
Total FLOPs: 137,472,507,904
Arithmetic Intensity: 409.66 FLOP/byte
Bound: compute
Theoretical SOL: 7.43 ms
```

### Step 3: Batch SOL for Level

```bash
python benchmark/kernelbench/compute_sol.py --level 2 --precision fp32
```

Generates `sol_report_level2_fp32.json` with SOL for all kernels.

---

## Evaluate Saved Kernels

```bash
python benchmark/kernelbench/eval_from_generations.py \
  --run-name my_run_level2 \
  --level 2
```

Re-evaluates `best_kernel.py` for each problem and writes `eval_results.json` under the run directory.

---

## Output Structure

```
runs/<run_name>/
├── generation_config.json     # Run configuration
├── summary.json               # Overall run summary
├── level2/
│   ├── 12_Gemm_Multiply_LeakyReLU/
│   │   ├── reference.py       # Original PyTorch model
│   │   ├── best_kernel.py     # Best generated kernel
│   │   ├── result.json        # Tuning result
│   │   └── candidates/
│   │       ├── success/       # Correct kernels
│   │       └── failed/        # Failed attempts
```
