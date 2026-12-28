"""Exercise CUDA context switching on real hardware. Require two devices by default."""

import argparse
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def checked(function, *args):
    status = function(*args)
    if status:
        raise RuntimeError(f"{function.__name__} failed with status {status}")


def check_product(lib, index, size):
    """Use an exact integer oracle and resize scratch buffers between switches."""
    elements = ct.c_float * (size * size)
    values = [(i % 11) - 5 + index for i in range(size * size)]
    diagonal = [i % 5 + 1 for i in range(size)]
    left = elements(*values)
    right = elements()
    for i, value in enumerate(diagonal):
        right[i * size + i] = value
    output = elements(*([1] * len(values)))
    dim = ct.c_int64(size)
    checked(lib.marrow_cuda_gemm_f32, 0, 0, dim, dim, dim, ct.c_float(1), left, dim,
            right, dim, ct.c_float(2), output, dim)
    expected = [value * diagonal[i % size] + 2 for i, value in enumerate(values)]
    if list(output) != expected:
        raise AssertionError(f"incorrect GEMM on device {index}, size {size}")


def switch(lib, index):
    checked(lib.marrow_cuda_set_device, index)
    if lib.marrow_cuda_current_device() != index:
        raise AssertionError(f"device {index} was not selected")


def check_device_copy(lib, pointer, index):
    source = ct.c_float(5 + index)
    output = ct.c_float()
    length = ct.c_uint64(ct.sizeof(source))
    count = ct.c_uint64(1)
    destination = ct.c_uint64(pointer.value + length.value)
    checked(lib.marrow_cuda_train_h2d_f32, pointer, ct.byref(source), count)
    checked(lib.marrow_cuda_train_d2d, destination, pointer, length)
    checked(lib.marrow_cuda_train_d2h_f32, ct.byref(output), destination, count)
    if output.value != source.value:
        raise AssertionError(f"device copy failed before kernel initialization on GPU {index}")


def check_training_product(lib, pointer, index):
    dim = ct.c_uint64(16)
    count = ct.c_uint64(256)
    matrix = ct.c_float * count.value
    source = matrix(*([index + 1] * count.value))
    target = ct.c_uint64(pointer.value + ct.sizeof(source))
    output = matrix()
    checked(lib.marrow_cuda_train_h2d_f32, pointer, source, count)
    checked(lib.marrow_cuda_train_gemm_f32, 0, 0, dim, dim, dim, ct.c_float(1), pointer,
            pointer, ct.c_float(0), target, 0)
    checked(lib.marrow_cuda_train_sync)
    checked(lib.marrow_cuda_train_d2h_f32, output, target, count)
    if list(output) != [16 * (index + 1) ** 2] * count.value:
        raise AssertionError(f"training GEMM failed on GPU {index}")


def check_kernels(lib, required, cubin, warm):
    path = os.fsencode(cubin)
    lib.marrow_cuda_train_scale.restype = None
    for index in list(range(required)) * 2:
        switch(lib, index)
        checked(lib.marrow_cuda_train_init, path, ct.c_uint64(len(path)))
        pointer = ct.c_uint64()
        checked(lib.marrow_cuda_train_alloc, ct.c_uint64(4096), ct.byref(pointer))
        try:
            source = ct.c_float(3 + index)
            output = ct.c_float()
            count = ct.c_uint64(1)
            checked(lib.marrow_cuda_train_h2d_f32, pointer, ct.byref(source), count)
            lib.marrow_cuda_train_scale(pointer, pointer, ct.c_float(7), count)
            checked(lib.marrow_cuda_train_sync)
            checked(lib.marrow_cuda_train_d2h_f32, ct.byref(output), pointer, count)
            if output.value != source.value * 7:
                raise AssertionError(f"training kernel failed on GPU {index}")
            check_training_product(lib, pointer, index)
            lib.marrow_cuda_train_get_disk_cache_hits.restype = ct.c_uint64
            if bool(lib.marrow_cuda_train_get_disk_cache_hits()) != warm:
                raise AssertionError(f"unexpected cache hits for GPU {index}, warm={warm}")
        finally:
            lib.marrow_cuda_train_free(pointer)
        print(f"PASS GPU {index} training scale and GEMM", flush=True)


def check_pool(lib, required):
    lib.marrow_cuda_train_live_allocs.restype = ct.c_uint64
    lib.marrow_cuda_train_free.restype = None
    for index in range(required):
        switch(lib, index)
        pointer = ct.c_uint64()
        checked(lib.marrow_cuda_train_alloc, ct.c_uint64(4096), ct.byref(pointer))
        try:
            owner = ct.c_int()
            driver = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
            # CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL reports the owning GPU even with UVA.
            checked(driver.cuPointerGetAttribute, ct.byref(owner), 9, pointer)
            if owner.value != index:
                raise AssertionError(f"GPU {index} received a pooled allocation from GPU {owner.value}")
            checked(driver.cuCtxSetCurrent, ct.c_void_p())
            switch(lib, index)
            check_device_copy(lib, pointer, index)
        finally:
            lib.marrow_cuda_train_free(pointer)
        if lib.marrow_cuda_train_live_allocs():
            raise AssertionError("live training allocation after free")
        print(f"PASS GPU {index} pooled allocation", flush=True)


def exercise(lib, required, cubin, warm):
    checked(lib.marrow_cuda_init)
    count = lib.marrow_cuda_device_count()
    if count < required:
        raise RuntimeError(f"need {required} visible devices, found {count}")
    allocations = {}
    length = ct.c_uint64(ct.sizeof(ct.c_float))
    stream = ct.c_uint64(0)
    host = ct.c_uint64()
    checked(lib.marrow_cuda_malloc_host, length, ct.byref(host))
    value = ct.c_float.from_address(host.value)
    try:
        for index in range(required):
            switch(lib, index)
            major, minor, memory = ct.c_int32(), ct.c_int32(), ct.c_uint64()
            checked(lib.marrow_cuda_device_info, ct.byref(major), ct.byref(minor), ct.byref(memory))
            print(f"GPU {index} sm_{major.value}{minor.value} {memory.value} MiB", flush=True)
            if major.value <= 0 or memory.value <= 0:
                raise AssertionError("invalid device information")
            pointer = ct.c_uint64()
            checked(lib.marrow_cuda_malloc, length, ct.byref(pointer))
            allocations[index] = pointer
            value.value = 77 + index
            checked(lib.marrow_cuda_h2d_async, pointer, ct.byref(value), length, stream)
            checked(lib.marrow_cuda_stream_sync, stream)
        for size in (16, 144, 32):
            for index, pointer in allocations.items():
                switch(lib, index)
                for invalid in (-1, count):
                    if lib.marrow_cuda_set_device(invalid) == 0 or lib.marrow_cuda_current_device() != index:
                        raise AssertionError("invalid device selection changed the context")
                check_product(lib, index, size)
                value.value = 0
                checked(lib.marrow_cuda_d2h_async, ct.byref(value), pointer, length, stream)
                checked(lib.marrow_cuda_stream_sync, stream)
                if value.value != 77 + index:
                    raise AssertionError(f"allocation on device {index} was corrupted")
                print(f"PASS GPU {index} GEMM {size} and buffer round-trip", flush=True)
        check_pool(lib, required)
        if cubin:
            check_kernels(lib, required, cubin, warm)
    finally:
        for index, pointer in allocations.items():
            switch(lib, index)
            checked(lib.marrow_cuda_free, pointer)
        switch(lib, 0)
        checked(lib.marrow_cuda_free_host, host)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--cubin", type=Path, help="Also run native training kernels after each device switch")
    args = parser.parse_args()
    cubin = str(args.cubin.resolve()) if args.cubin else ""
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as directory:
        library = Path(directory) / ("shim.dll" if os.name == "nt" else "shim.so")
        compiler = os.environ.get("BLOOD_CC") or ("clang" if os.name == "nt" else "cc")
        command = [compiler, "-shared", "-O2", "pkg/marrow_cuda/cuda_shim.c", "-o", str(library)]
        if os.name != "nt":
            command.extend(["-fPIC", "-ldl", "-lm"])
        subprocess.run(command, cwd=root, check=True)
        # Use a child so Windows unloads the DLL before deleting the temporary directory.
        script = (
            "import ctypes,sys,cuda_multidevice as test\n"
            "test.exercise(ctypes.CDLL(sys.argv[1]), int(sys.argv[2]), sys.argv[3], len(sys.argv) > 4)"
        )
        cache = Path(directory) / "algorithms.bin"
        env = dict(os.environ, MARROW_CUBLASLT_CACHE=str(cache), PYTHONIOENCODING="utf-8")
        command = [sys.executable, "-B", "-c", script, str(library), str(args.devices), cubin]
        subprocess.run(command, cwd=root / "tests", check=True, env=env, timeout=60)
        if cubin:
            caches = list(Path(directory).glob("algorithms.bin*"))
            if len(caches) != args.devices:
                raise AssertionError(f"expected one cache per GPU, found {len(caches)}")
            subprocess.run([*command, "warm"], cwd=root / "tests", check=True, env=env, timeout=60)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
