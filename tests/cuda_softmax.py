"""Check short and long attention rows in a compiled graph_ops cubin against torch."""

from __future__ import annotations

import ctypes as c
import sys
from pathlib import Path

import torch


def main(path: Path) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(2026)
    torch.cuda.init()
    torch.empty(1, device="cuda")
    driver = c.WinDLL("nvcuda.dll") if sys.platform == "win32" else c.CDLL("libcuda.so.1")

    def call(function_name, *args):
        status = getattr(driver, function_name)(*args)
        if status:
            raise RuntimeError(function_name, status)

    module = c.c_void_p()
    kernel = c.c_void_p()
    call("cuModuleLoadData", c.byref(module), path.read_bytes())
    try:
        call("cuModuleGetFunction", c.byref(kernel), module, b"k_softmax_causal_f32")
        stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
        peak = 0
        count = 0
        for cols in (1, 7, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129, 257, 513):
            for causal in (0, 1):
                for seq_q in (13, cols):
                    rows = seq_q * 2
                    x = torch.randn(rows, cols, device="cuda") * 40
                    actual = x.clone()
                    if causal:
                        qs = torch.arange(rows, device="cuda")[:, None] % seq_q
                        x.masked_fill_(torch.arange(cols, device="cuda")[None, :] > qs, -torch.inf)
                    expected = x.softmax(dim=-1)
                    params = [c.c_uint64(actual.data_ptr())]
                    params.extend(c.c_uint32(v) for v in (rows, cols, seq_q, causal))
                    args = (c.c_void_p * len(params))(*(c.addressof(v) for v in params))
                    threads = 32 if cols <= 128 else 256
                    call("cuLaunchKernel", kernel, rows, 1, 1, threads, 1, 1, 0, stream, args, None)
                    torch.cuda.synchronize()
                    torch.testing.assert_close(actual, expected, atol=1.3e-6, rtol=1e-5)
                    peak = max(peak, (expected - actual).abs().max().item())
                    count += 1
        print(count, "passed, max absolute error", peak)
    finally:
        call("cuModuleUnload", module)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/marrow_cuda_graph_ops.cubin"))
