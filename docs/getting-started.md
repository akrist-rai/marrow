# Getting Started

This guide covers installation, minimal Blood setup, running the five examples, and using the `marrow_run` command-line tool.

## Prerequisites

Install these tools before building `marrow`:

- **Blood `v0.0.24`** compiler on `PATH`.
- **Clang / LLVM** (`BLOOD_CC` on Windows).
- Optional: **CUDA toolkit** for `marrow_cuda` on Windows or Linux.
- Optional: **Xcode Command Line Tools** for `marrow_metal` on Apple Silicon macOS.
- Optional: **uv** and Python with `torch` and `numpy` to export `.pt2` models.

## Build from source

1. Clone the repository.

```bash
git clone https://github.com/codepawl/marrow.git
cd marrow
```

2. Run the setup script for your platform. It runs `blood check` and `blood test`, builds the CLIs and compiles CUDA kernels on NVIDIA systems.

macOS / Linux:

```bash
./scripts/install.sh
```

Windows (PowerShell 5.1+):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install.ps1 -Global
```

The installer builds five CLIs in `build/`, including `marrow_hub`. On Windows, `-Global` copies them to `~/.local/bin`. Pass `-InstallDir` with `-Global` to choose another destination.

On a machine with `nvidia-smi`, install the CUDA toolkit, LLVM with `llc` and `opt`, a host C++ compiler and `uv`. The installer builds five CUDA kernel files for the first GPU. Set `MARROW_GPU_ARCH` to override the target (for example `sm_86`). To skip the CUDA build, use `-CpuOnly` on Windows or set `MARROW_CPU_ONLY=1` on Linux. To build just the kernels later, run `uv run --no-project python tools/build_cuda_train.py --all` and keep the five `.cubin` files beside the executables.

3. Run the core workspace test suite anytime from the repository root.

```bash
blood test
```

Blood prints a summary line such as `ok listed=0 picked=N executed=... passed=N failed=0 skipped=0 refused=0 cached=...`, where `picked` and `passed` equal the total test count and `cached` counts unchanged suites reused from cache.

## Create a standalone project

Use Blood 0.0.24 with [marrow v0.3.1](https://github.com/codepawl/marrow/releases/tag/v0.3.1). For a reproducible checkout, add `--branch v0.3.1` to the clone command above. If you import individual packages, pin all six to `--tag=v0.3.1` so the builder APIs match the example.

```bash
uv run --no-project python scripts/new_project.py ../my-model
cd ../my-model
blood run --release marrow_transformer_lm.main
```

The script copies the six core packages and their manifests into an empty project, creates `package.lock`, fetches the Blood dependencies and runs `blood check`. Edit `app/main.blood` in that project. Keep the copied packages and lockfile together. The app can build independently of the source checkout.

To train a CNN on handwritten digits, pass `--example digits` with a different destination and follow [the digits guide](../examples/digits/README.md). It includes the data preparation script and a PyTorch check of the reloaded model.

## Minimal Blood program

Core ops that require a compute backend expect `provide { marrow_core.Backend.CpuSimd }` inside `main`. Allocate temporary tensors inside `begin_scope` and `end_scope`:

```blood
namespace my_app

pub fn main() -> u8 needs { std.sys.Stdio } {
    let ctx = marrow_core.Context.default(42u64)
    let mark = ctx.begin_scope()
    provide { marrow_core.Backend.CpuSimd } {
        let a = ctx.from_f32_slice([1.0f32, 2.0f32], [2u64], false) catch { _ => return 1u8 }
        let b = ctx.from_f32_slice([3.0f32, 4.0f32], [2u64], false) catch { _ => return 1u8 }
        let sum = ctx.add(a, b) catch { _ => return 1u8 }
        let vals = ctx.to_f32_vec(sum) catch { _ => return 1u8 }
        std.sys.Stdio.write_out("len=${vals.len()}\n") catch { _ => {} }
    }
    ctx.end_scope(mark)
    0u8
}
```

## Run the five examples

Run the example verification script to compile and execute all five examples under [examples/](../examples/README.md).

```bash
uv run --no-project --with torch --with numpy python tests/phase11_examples_gate.py
```

The script prints `PASS` for `quickstart`, `cnn_resnet`, `rnn_sequence`, `transformer_lm`, and `pt2_inference`.

| Example | Directory | What it demonstrates |
| --- | --- | --- |
| MLP quickstart | `examples/quickstart` | `Linear`, `AdamW`, and in-memory `safetensors` export |
| Residual CNN | `examples/cnn_resnet` | `Conv2d`, `BatchNorm2d`, skip connection, and `fuse_conv_bn_eval` |
| Sequence classifier | `examples/rnn_sequence` | `LSTM`, `clip_grad_norm_`, and `AdamW` |
| Causal Transformer LM | `examples/transformer_lm` | `TransformerBlock` with RoPE/GQA and `KVCache` greedy decoding |
| `.pt2` inference | `examples/pt2_inference` | Zero-CPython `.pt2` execution and Perfetto trace export |

## `marrow_run` CLI reference

Choose a separate JSONL file for `--telemetry`. Version 0.3.1 checks for conflicts with training data and checkpoint files before writing. To resume, use the original data file. Changing line endings changes the checkpoint's data fingerprint.

Use `marrow_run <command> --help` to see the options for an individual command. For a complete training and checkpoint example, see [Train from scratch and resume](../skill/recipes/custom-models-and-training.md#5-train-from-scratch-and-resume).

### Find and run a model

```bash
marrow_hub pull hf://HuggingFaceTB/SmolLM2-135M-Instruct:config.json
marrow_hub pull hf://HuggingFaceTB/SmolLM2-135M-Instruct:tokenizer.json
marrow_hub pull hf://HuggingFaceTB/SmolLM2-135M-Instruct:tokenizer_config.json
marrow_hub pull hf://HuggingFaceTB/SmolLM2-135M-Instruct:model.safetensors
marrow_run models --json
marrow_run fit SmolLM2-135M-Instruct --json
marrow_run generate SmolLM2-135M-Instruct --device cpu --prompt "What is the capital of France?"
marrow_run chat SmolLM2-135M-Instruct --device cpu
```

Each pull downloads one file. The hub stores files under `MARROW_CACHE_DIR/hub`, then `HF_HOME/hub` if the first variable is unset. The default is `~/.cache/marrow_hf/hub`. Set `MARROW_MODEL_DIR` to scan a separate collection. The runner and server accept a path, an exact name or a unique partial match.

`fits` estimates the memory budget. Check `generation` separately for the architecture route. An unknown architecture needs a loader check. A recognized architecture still requires valid compatible weights. For a BERT encoder, export the graph as `.pt2`.

Automatic formatting reads common template markers from the tokenizer and preserves already formatted prompts. Use `--chat-format raw` for a plain continuation or a custom template. Qwen3 accepts `--no-think` in chat mode and single-turn generation. In chat, use `/reset` to clear history and `/quit` to exit.

### Save and reload quantized weights

Create an empty directory called `packed`. Copy `config.json`, `tokenizer.json` and the tokenizer configuration there from your source model. Then run the following commands from its parent directory.

```bash
marrow_run quantize SmolLM2-135M-Instruct --mode i4 --group-size 64 --out packed/model.safetensors
marrow_run generate packed --prompt "What is the capital of France?"
```

Use `--mode i8` for per-channel INT8. A local directory must contain one unsharded `model.safetensors`. A standalone weights file lacks the configuration and tokenizer that generation needs.

### Run an exported graph

The runner accepts `.pt2` models and a subset of ONNX on CPU. Use `--inspect` to check a graph and its input order.

```text
marrow_run <model.pt2|model.onnx> [--in file.npy]... [--out file.npy]... [--trace trace.json] [--warmup N] [--iters M] [--bench] [--version] [--help]
```

| Flag | Purpose |
| --- | --- |
| `--in <file.npy>` | Add an input tensor file (repeat for multi-input models) |
| `--out <file.npy>` | Write an output tensor file (repeat for multi-output models) |
| `--trace <trace.json>` | Export a Perfetto / Chrome Trace JSON file |
| `--warmup <N>` | Run `N` unmeasured warmup passes before timing |
| `--iters <M>` | Run `M` timed inference passes (`M >= 1`) |
| `--bench` | Print JSON latency summary (`load_ms`, `warmup`, `iters`, `median_ms`, `mean_ms`, `min_ms`, `nodes`) |
| `--version`, `-V`, `-v` | Print the `marrow_run` version and exit |
| `--help`, `-h` | Print CLI usage text and exit |

FP16 `.npy` inputs can be passed directly to `.pt2`. ONNX inputs must be float32. For `Bf16` and `F16` `.pt2` models, `marrow_run` accepts `float32` `.npy` inputs because NumPy `.npy` lacks `bfloat16`. It prints a `stderr` warning and upcasts weights to `F32` on CPU. Integer inputs (`I64`) must match the expected input dtype and fail with `DTypeMismatch` if given `float32`.
