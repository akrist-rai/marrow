# Agent and Developer Quickstart

This guide helps developers and AI coding agents inspect hardware, run models, and verify changes in `marrow` with machine-readable JSON output.

## Inspect hardware and toolchain

Run the unified CLI to check your OS, Blood compiler, GPU backend, and compiled binaries.

```sh
uv run --no-project python tools/marrow_cli.py doctor --json
```

The command prints one JSON object with `blood_bin`, `cuda_gpu`, `metal_gpu`, `marrow_run_ready`, `recommended_backend`, `core_caps`, and `core_unsafe`.

## Inspect and run `.pt2` models without Python

`marrow_run` executes exported `.pt2` models on CPU with zero Python runtime. It supports fast metadata-only inspection, runtime discovery, and structured JSON output.

1. Query supported formats and flags.

```sh
./build/marrow_run --info
```

It prints one JSON object containing `version`, `backend`, `core_caps`, `core_unsafe`, `formats`, and `flags`.

2. Inspect a `.pt2` model without loading weight tensors.

```sh
./build/marrow_run model.pt2 --inspect
```

It prints JSON with `inputs` (`name`, `dtype`, `shape`), `outputs`, `weights`, and `nodes`.

3. Run inference with JSON status and structured JSON errors.

```sh
./build/marrow_run model.pt2 --in input.npy --out output.npy --format json
```

On success, stdout receives one JSON object with `status`, `load_ms`, `warmup`, `iters`, `median_ms`, `mean_ms`, `min_ms`, `nodes`, and `outputs`. On failure, stderr receives `{"status":"error","code":...,"message":...}` with a non-zero exit code.

You can also invoke these flows through `tools/marrow_cli.py`:

```sh
uv run --no-project python tools/marrow_cli.py inspect model.pt2 --json
uv run --no-project python tools/marrow_cli.py run model.pt2 --in input.npy --out output.npy --bench --json
```

## Run GPU KV-cache and quantized decode

`tools/marrow_cli.py` detects CUDA on Windows/Linux and Metal on macOS automatically.

1. Verify GPU KV-cache decode parity and zero VRAM leaks.

```sh
uv run --no-project python tools/marrow_cli.py decode --verify --json
```

2. Verify weight-only INT8 and INT4 GEMM, decode parity, and direct quantized `safetensors` GPU loading.

```sh
uv run --no-project python tools/marrow_cli.py quant --verify --json
```

3. Run full throughput benchmarks against PyTorch and MLX.

```sh
uv run --no-project python tools/marrow_cli.py decode --out build/gpu-kv-decode.json
uv run --no-project python tools/marrow_cli.py quant --out build/quant-decode.json
```

## Save and load quantized decoders directly on GPU

Pure-Blood `marrow_nn` packs a `Sequential` causal decoder into compact `I8` or `U8` tensors without materializing F32 projections on reload.

```blood
let q_ctx = marrow_core.Context.default(0u64)
let state = model.pack_quantized_state(mut q_ctx, ctx, reg, marrow_nn.DecodeMode.Int4, 64u64)?
let bytes = marrow_io.write_safetensors(q_ctx, state)?

let load_ctx = marrow_core.Context.default(0u64)
let loaded = marrow_io.read_safetensors(mut load_ctx, bytes.view_of(), true)?
let gen = marrow_nn.DecoderGenerator.from_quantized_state(
    load_ctx, loaded, plan.shape, max_seq, marrow_nn.DecodeMode.Int4, 64u64,
)?
let tokens = gen.generate(prompt, marrow_nn.GenerateConfig.greedy(64u64))?
gen.close()?
```

## Verify repository invariants

Run one command to execute `blood check`, `blood test`, and `tests/regression_guard.py`.

```sh
uv run --no-project python tools/marrow_cli.py check --json
```

## Rules for agents editing `marrow`

- Keep `marrow_core`, `marrow_autograd`, `marrow_distributions`, `marrow_nn`, `marrow_optim`, `marrow_io`, `marrow_tokenizer`, `marrow_prof`, and `marrow_test` at `caps: []` with `0 unsafe`.
- Keep platform FFI packages (`marrow_cblas_sys`, `marrow_cuda`, `marrow_metal`, `marrow_cuda_nn`, `marrow_metal_nn`) outside root `workspace.blood`.
- Pass read-only Blood parameters by default view instead of `mut`, and wrap intentional integer hashes with modulo or `@overflow(wrap)`.
- Call `gen.close()?` or `ctx.end_scope_device(mark)` before exiting so GPU `live_allocs()` returns to zero.
- Run `tests/regression_guard.py` and `tests/test_benchmark_fairness.py` after any kernel, CLI, or benchmark doc edit.
