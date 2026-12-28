"""Build hybrid_ops.cu (Gated DeltaNet + partial-RoPE gated attention + q8_0 KV) into a cubin."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "pkg" / "marrow_cuda" / "kernels" / "hybrid_ops.cu"
OUTPUT = ROOT / "build" / "marrow_cuda_hybrid_ops.cubin"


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


def build(output, arch):
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="cuda-hybrid-") as temp:
        target = Path(temp) / output.name
        subprocess.run(["nvcc", "--cubin", "-O3", f"-arch={arch}", *host_compiler(),
                        str(SOURCE), "-o", str(target)], check=True, cwd=temp)
        target.replace(output)
    print(f"Built {output.name} ({arch})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="native", help="nvcc architecture such as sm_86")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.output.resolve(), args.arch)
