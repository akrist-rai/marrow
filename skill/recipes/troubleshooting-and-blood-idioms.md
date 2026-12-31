# Troubleshooting and Blood v0.0.28 Idioms

## 1. Blood v0.0.28 Language Rules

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
- `Context.from_f32_slice(values, shape, pinned)` takes `pinned`, not `requires_grad`. Call `ctx.set_requires_grad(t, true)?` explicitly on every trainable leaf tensor.
- `Context.to_f32_vec(t)` requires `Device.Cpu`. Move GPU tensors with `let cpu_t = ctx.to_device_backend(t, Device.Cpu)?` before reading values back on the host.
- Leading-dot `.Some(...)` or `.None` in a `let x = match ...` expression needs an explicit `Option<T>` annotation in Blood `0.0.28`.

## 2. Windows Setup and Global Install

Install Blood 0.0.28, LLVM and uv as described in [Getting Started](../../docs/getting-started.md#build-from-source). In PowerShell, resolve Clang from PATH before running the installer.

```powershell
$env:BLOOD_CC = (Get-Command clang.exe -ErrorAction Stop).Source
powershell -ExecutionPolicy Bypass -File scripts/install.ps1
$env:Path = "$PWD\build;$env:Path"
marrow_run doctor --json
```

Use `-CpuOnly` to skip CUDA compilation or `-Global` to copy the build to the install directory. Keep the checkout for the project launcher.

Keep `marrow_cuda_*.cubin` beside `marrow_run.exe` (or set `MARROW_CUDA_CUBIN` / `MARROW_CUDA_HYBRID_CUBIN`).

## 3. Rebuilding CUDA Cubins (Portable `--arch fatbin` or Native `sm_86`)

```sh
# Portable multi-arch SASS+PTX fatbin (sm_75/80/86/89/90, avoids CUresult=209 on remote GPUs like L4)
uv run --no-project python tools/build_cuda_train.py --all --arch fatbin

# Single local GPU build
uv run --no-project python tools/build_cuda_train.py --all --arch sm_86
```

Verify the detected GPU compute capability with `marrow_run doctor --json` (field `cuda_sm`).

Do not include `<windows.h>` inside headers included by `tools/marrow_run/stream_shim.c` because `pkg/marrow_cuda/cuda_shim.c` uses lightweight manual Win32 externs. Use `SRWLOCK` / `CONDITION_VARIABLE` or `FindFirstFileA` externs wrapped in `extern "C"` for C++ compatibility.

When compiling standalone C++ unit tests with Clang 21 against VS 2026 STL headers, pass `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`.

## 4. Verification Gates and Guards

```sh
blood check --frozen --all-errors
blood test --frozen
uv run --no-project python tests/regression_guard.py
uv run --no-project --with numpy python tests/test_benchmark_fairness.py
```

Common `regression_guard.py` failures:
- `core_sandbox`: one of the 7 pure core packages gained a capability or `unsafe`. Move FFI into an opt-in package.
- `paths_and_dashes`: remove personal home paths, em dashes, or en dashes from tracked `.md` and code files.
- `cuda_smem_barriers`: missing `__syncthreads()` between shared-memory writes and reads.

## 5. macOS on Apple Silicon

Use Blood 0.0.28, Xcode Command Line Tools and Python 3.10 or later. Check `python3 --version` first. In the checkout, run the installer and verify the Metal backend.

```bash
./scripts/install.sh
export PATH="$PWD/build:$PATH"
marrow_run doctor --json
```
