"""Build train_ops.cu for the current GPU without modifying the global toolchain."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

if __package__:
    from .cuda_build import build_cubin
else:
    from cuda_build import build_cubin

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "pkg" / "marrow_cuda" / "kernels" / "train_ops.cu"
OUTPUT = ROOT / "build" / "marrow_cuda_train_ops.cubin"


def build(output, arch, source=SOURCE):
    build_cubin(source, output, arch)


def build_all(arch):
    """Build the full runtime set, including kernels loaded relative to the executable."""
    import build_cuda_graph
    import build_cuda_hybrid
    import marrow_nvptx

    if arch == "native":
        capability = subprocess.check_output([
            "nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "--id=0",
        ], text=True).strip()
        major, minor = capability.split(".")
        arch = f"sm_{int(major)}{int(minor)}"
    os.environ["MARROW_GPU_ARCH"] = arch
    build(OUTPUT, arch)
    build_cuda_graph.build(build_cuda_graph.OUTPUT, arch)
    build_cuda_hybrid.build(build_cuda_hybrid.OUTPUT, arch)
    build(OUTPUT.with_name("marrow_cuda_e4_ops.cubin"), arch, SOURCE.with_name("e4_ops.cu"))
    if marrow_nvptx.main() != 0:
        raise SystemExit("Failed to compile Blood CUDA kernels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default=os.environ.get("MARROW_GPU_ARCH", "native"), help="nvcc architecture such as sm_86")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--all", action="store_true", help="build all five runtime cubins")
    args = parser.parse_args()
    if args.all:
        build_all(args.arch)
    else:
        build(args.output.resolve(), args.arch)
