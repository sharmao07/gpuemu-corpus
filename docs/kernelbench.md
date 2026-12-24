# The corpus in KernelBench format

`python -m gpuemu_corpus.export kernelbench` writes the 28 ops as
[KernelBench](https://github.com/ScalingIntelligence/KernelBench)
(problem, solution) pairs, so KernelBench, or any harness that reads its format
(robust-kbench, KernelBench-Verified and others), can score its own correctness
check on the corpus's seeded bugs and controls.

This is plumbing: the files are written and loaded on a CPU in CI, but no
KernelBench run on a GPU has been made with them yet, and no result is claimed.

## Export

```bash
pip install "gpuemu-corpus[kernelbench] @ git+https://github.com/skelf-labs/gpuemu-corpus.git"
python -m gpuemu_corpus.export kernelbench --out kb-export        # all 28 ops
python -m gpuemu_corpus.export kernelbench --out kb-export --ops softmax,softmax_llm_buggy
```

Writing needs neither torch nor a GPU; loading the files needs torch (the
`kernelbench` extra adds `torch>=2.2` on Python 3.11+).

```
kb-export/
  manifest.json                 one entry per op (below)
  problems/NN_<op>.py           Model, get_inputs(), get_init_inputs()
  solutions/NN_<op>.py          the corpus kernel verbatim + ModelNew
```

- **`Model`** runs the op's fp64 reference script (`ref_fp64.py`) verbatim, in
  numpy, and returns the result in the input dtype: the same reference the
  gpuemu daemon uses. A buggy op shares its control's reference
  (`reference_op` in the manifest).
- **`ModelNew`** is the corpus kernel file unchanged, followed by a small
  wrapper that hands the input tensors to its `run()` as numpy arrays and
  returns a tensor on the input's device.
- **`get_inputs()`** returns float32 standard-normal tensors (`torch.randn`,
  seed 0) at the largest candidate of each `op_schema` dimension, e.g.
  `[8, 128, 1025]` for the elementwise ops. KernelBench fixes one shape per
  problem; the manifest's `shape_candidates` lists the others, which is where
  gpuemu's shape fuzzing finds most of the corpus bugs.
- **`manifest.json`** marks each op `control` or `buggy` and carries its
  source, notes, dtypes, the corpus tolerances and `requires_gpu`.

## Run KernelBench on it (GPU needed)

The 22 Triton kernels need a CUDA GPU. From a KernelBench checkout, one pair at
a time:

```bash
uv run python scripts/run_and_check.py ref_origin=local \
    ref_arch_src_path=/path/to/kb-export/problems/23_softmax_llm_buggy.py \
    kernel_src_path=/path/to/kb-export/solutions/23_softmax_llm_buggy.py \
    eval_mode=local backend=triton
```

Loop over `manifest.json` to score all 28, and count how many `buggy` entries
your check rejects and how many `control` entries it accepts.

Things to know before reading the numbers:

- The six numpy stand-ins (`log_softmax`, `log_softmax_llm_buggy`, `softmax`, `layernorm`, `matmul`,
  `softmax_llm_buggy`) are CPU code. They are useful for checking a harness's
  plumbing, but KernelBench's static checks may reject a `ModelNew` that does
  no GPU work, so score them separately or leave them out.
- `ModelNew` copies tensors to and from numpy around the kernel call; timing
  numbers from these files mean nothing.
- Under KernelBench's fp32 rule (`allclose`, atol = rtol = 1e-4) on the exported
  inputs, the four numpy controls and `log_softmax_llm_buggy` pass and `softmax_llm_buggy` fails, on a CPU
  (`tests/test_export_kernelbench.py`). The Triton ops have not been run in this
  format.

## What CI checks

`tests/test_export_kernelbench.py` exports every op and checks that each file
defines `Model`, `ModelNew`, `get_inputs` and `get_init_inputs`, that each
solution starts with its corpus kernel verbatim, and, with torch installed (the
`kernelbench export` CI job, CPU-only torch): that each exported `Model` gives
exactly the output of its `ref_fp64.py` run as the daemon runs it, that the
only `softmax_llm_buggy` fails on these narrow-range inputs, and that the Triton solutions load and ask for
a CUDA GPU.
