# Troubleshooting and Blood v0.0.24 Idioms

## 1. Blood v0.0.24 Language Rules

- Pass `mut ctx` explicitly. `let mut` is not Blood syntax.
- Do not escape quotes inside `${...}` interpolation. Write inner string literals unescaped: `"${helper("arg")}"`.
- Do not nest two calls borrowing `mut ctx, mut tape` in the same expression. Bind intermediate tensors with `let`.
- `needs { ... }` precedes `fails { ... }`. Stored `fn(...)` pointers cannot carry `needs` or `fails`. Use a `service` + `layer` instead.
- Return owned values from `view` parameters with `.clone()`, or mark the parameter `move`.
- When a callee takes `mut flag: bool`, write `mut flag` at the call site too.
- `linear struct` guards (like `NoGradGuard`) must be consumed exactly once via `restore_grad(move guard)`.
- `std.os.args()` omits `argv[0]`. `std.Vec.pop()` fails with `std.NotFound`.
- Float parsing lives at `std.num.parse_f64` (not `std.text.parse_f64`).
- `std.sys.Stdio` has `write_err_bytes` and `eprintln` (no `eprint`). `str` uses `.push(...)` (not `.push_str(...)`, which belongs to `std.bytes.Bytes`).

## 2. Windows Setup and Global Install

Put Blood and LLVM on `PATH` and set `BLOOD_CC`:

```powershell
$env:PATH = "D:\tools\blood-0.0.24\bin;D:\tools\llvm-21.1.8\bin;$env:PATH"
$env:BLOOD_CC = "D:\tools\llvm-21.1.8\bin\clang.exe"
```

Build and install all 4 release CLIs plus CUDA cubins to `~/.local/bin`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install.ps1 -Global
```

Keep `marrow_cuda_*.cubin` beside `marrow_run.exe` (or set `MARROW_CUDA_CUBIN` / `MARROW_CUDA_HYBRID_CUBIN`).

## 3. Rebuilding CUDA Cubins (`sm_86`)

```sh
uv run --no-project python tools/build_cuda_train.py --arch sm_86
uv run --no-project python tools/build_cuda_hybrid.py --arch sm_86
```

Do not include `<windows.h>` inside headers included by `tools/marrow_run/stream_shim.c` because `pkg/marrow_cuda/cuda_shim.c` uses lightweight manual Win32 externs. Use `SRWLOCK` / `CONDITION_VARIABLE` or `FindFirstFileA` externs wrapped in `extern "C"` for C++ compatibility.

When compiling standalone C++ unit tests with Clang 21 against VS 2026 STL headers, pass `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`.

## 4. Verification Gates and Guards

```sh
blood check --all-errors
blood test
uv run --no-project python tests/regression_guard.py
uv run --no-project python tests/phase_hybrid_backlog_gate.py --out results/hybrid_backlog_pc.json
uv run --no-project python tests/phase_e5_scaling_ecosystem_gate.py
uv run --no-project python tests/demo_wow1_runner.py
```

Common `regression_guard.py` failures:
- `core_sandbox`: one of the 7 pure core packages gained a capability or `unsafe`. Move FFI into an opt-in package.
- `paths_and_dashes`: remove personal home paths, em dashes, or en dashes from tracked `.md` and code files.
- `cuda_smem_barriers`: missing `__syncthreads()` between shared-memory writes and reads.

## 5. macOS on Apple Silicon

In a macOS checkout with Blood and Xcode Command Line Tools on your path, run

```bash
blood pkg fetch
blood check --all-errors
blood test
blood build --release marrow_run.main -o marrow_run
./marrow_run doctor --json
```
