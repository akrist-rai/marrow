"""Build the optional Apple Accelerate version of the native .pt2 runner."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("marrow_core", "marrow_io", "marrow_prof", "marrow_cblas_sys")


def replace_once(path: Path, old: str, new: str) -> None:
    source = path.read_text(encoding="utf-8")
    if source.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r} in {path.name}")
    path.write_text(source.replace(old, new), encoding="utf-8")


def prepare_workspace(target: Path) -> None:
    for name in PACKAGES:
        shutil.copytree(ROOT / "pkg" / name, target / "pkg" / name)
    app = target / "tools" / "marrow_run"
    shutil.copytree(ROOT / "tools" / "marrow_run", app)
    # Only the isolated test and application roots provide blas.cblas.Sys.
    for root in (target / "pkg" / "marrow_cblas_sys", app):
        replace_once(root / "package.blood", "    deps: [",
                     '    ffi: Ffi { symbols: ["cblas_sgemm"], macos: Link { frameworks: ["Accelerate"] } }\n    deps: [')
    members = [f'        "pkg/{name}",' for name in PACKAGES]
    members.append('        "tools/marrow_run",')
    (target / "workspace.blood").write_text(
        "Workspace {\n    members: [\n" + "\n".join(members) + "\n    ]\n}\n",
        encoding="utf-8",
    )
    replace_once(
        app / "package.blood", "    deps: [",
        '    deps: [\n'
        '        Dep { name: "blas", source: .Blood }\n'
        '        Dep { name: "blas.cblas", source: .Blood, allow_ffi: true }\n'
        '        Dep { name: "marrow_cblas_sys", allow_ffi: true }',
    )
    main = app / "main.blood"
    replace_once(main, "provide { marrow_core.Backend.CpuSimd }",
                 "provide { blas.cblas.Sys, blas.cblas.Live, marrow_cblas_sys.Cblas }")
    replace_once(main, "let ctx = marrow_core.Context.default(0u64)",
                 "let ctx = marrow_core.Context.default(0u64)\n    ctx.vector_erf = true")
    replace_once(main, "(Backend.CpuSimd)", "(Apple Accelerate, vector erf GELU)")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.platform != "darwin":
        raise SystemExit("The Accelerate runner requires macOS. Use the default CPU build on other platforms.")
    blood = os.environ.get("BLOOD_BIN") or shutil.which("blood")
    if not blood:
        raise SystemExit("Set BLOOD_BIN or put blood on PATH.")
    output = ROOT / "build" / "marrow_run_accelerate"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="accelerate-", dir=output.parent) as tmp:
        workspace = Path(tmp)
        prepare_workspace(workspace)
        for args in (["pkg", "lock"], ["pkg", "fetch"], ["check"], ["test", "marrow_cblas_sys"]):
            subprocess.run([blood, *args], cwd=workspace, check=True)
        binary = workspace / output.name
        subprocess.run([blood, "build", "marrow_run.main", "--release", "-o", binary],
                       cwd=workspace, check=True)
        subprocess.run([binary, "--version"], check=True)
        binary.replace(output)
    print(f"Built {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
