"""Build one CUDA kernel module in an isolated compiler working directory."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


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


DEFAULT_FATBIN_ARCHES = ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90")
DEFAULT_PTX_ARCH = "compute_90"


def build_cubin(source: Path, output: Path, arch: str):
    output = output.absolute()
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="cuda-") as temp:
        target = Path(temp) / output.name
        # nvcc can fail while setting up MSVC if its temporary path contains spaces.
        # Use the compiler's private working directory without changing the parent environment.
        env = dict(os.environ, TEMP=".", TMP=".") if os.name == "nt" else None
        if arch == "fatbin":
            gencode_flags = []
            for sm in DEFAULT_FATBIN_ARCHES:
                cap = sm.replace("sm_", "compute_")
                gencode_flags.extend(["-gencode", f"arch={cap},code={sm}"])
            gencode_flags.extend(["-gencode", f"arch={DEFAULT_PTX_ARCH},code={DEFAULT_PTX_ARCH}"])
            cmd = [
                "nvcc", "--fatbin", "-O3", *gencode_flags, *host_compiler(),
                str(source.absolute()), "-o", str(target),
            ]
        else:
            cmd = [
                "nvcc", "--cubin", "-O3", f"-arch={arch}", *host_compiler(),
                str(source.absolute()), "-o", str(target),
            ]
        subprocess.run(cmd, check=True, cwd=temp, env=env)
        target.replace(output)
    print(f"Built {output.name} ({arch})")
