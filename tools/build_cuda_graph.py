"""Build graph_ops.cu into build/marrow_cuda_graph_ops.cubin."""
import argparse
from pathlib import Path
import sys

if __package__:
    from .cuda_build import build_cubin
else:
    from cuda_build import build_cubin

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "pkg" / "marrow_cuda" / "kernels" / "graph_ops.cu"
OUTPUT = ROOT / "build" / "marrow_cuda_graph_ops.cubin"


def build(output, arch):
    build_cubin(SOURCE, output, arch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="native", help="nvcc architecture such as sm_86")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.output.resolve(), args.arch)
