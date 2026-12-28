"""Build train_ops.cu for the current GPU without modifying the global toolchain."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "pkg" / "marrow_cuda" / "kernels" / "train_ops.cu"
OUTPUT = ROOT / "build" / "marrow_cuda_train_ops.cubin"


def host_compiler():
    if os.name != "nt":
        return []
    ccbin = os.environ.get("NVCC_CCBIN", "").strip()
    if ccbin:
        return ["-ccbin", ccbin]
    if shutil.which("cl"):
        return []
    program_files = os.environ.get("ProgramFiles(x86)", "")
    if program_files:
        vswhere = Path(program_files) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        if vswhere.is_file():
            candidates = subprocess.check_output([
                str(vswhere), "-latest", "-products", "*", "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-find", r"VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe",
            ], text=True).splitlines()
            if candidates:
                return ["-ccbin", str(Path(sorted(candidates)[-1]).parent)]
    raise FileNotFoundError("Run from a Visual Studio x64 developer shell or set NVCC_CCBIN")


def build(output, arch, source=SOURCE):
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="cuda-train-") as temp:
        target = Path(temp) / output.name
        subprocess.run(["nvcc", "--cubin", "-O3", f"-arch={arch}", *host_compiler(),
                        str(source), "-o", str(target)], check=True, cwd=temp)
        target.replace(output)
    print(f"Built {output.name} ({arch})")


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
