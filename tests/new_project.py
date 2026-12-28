"""Build and run the standalone tiny model in a fresh consumer workspace."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    blood = shutil.which(os.environ.get("BLOOD", "blood"))
    if not blood:
        sys.exit("Put blood on PATH or set BLOOD to its executable.")
    compiler = Path(blood).resolve()
    with tempfile.TemporaryDirectory(prefix="marrow consumer ") as directory:
        project = Path(directory) / "my-model"
        create = [sys.executable, ROOT / "scripts" / "new_project.py", project, "--blood", compiler]
        subprocess.run(create, cwd=ROOT, check=True)
        for package in ("core", "autograd", "nn", "optim", "io", "tokenizer"):
            manifest = Path("pkg") / f"marrow_{package}" / "package.blood"
            if (project / manifest).read_bytes() != (ROOT / manifest).read_bytes():
                sys.exit(f"Unexpected package manifest: {manifest}")
        if not (project / "package.lock").is_file():
            sys.exit("Missing consumer package.lock.")

        binary = "model.exe" if os.name == "nt" else "model"
        subprocess.run(
            [compiler, "build", "--release", "marrow_transformer_lm.main", "-o", binary],
            cwd=project,
            check=True,
        )
        output = subprocess.check_output([project / binary], cwd=project, encoding="utf-8")
        print(output, end="")
        result = re.search(r"loss ([0-9.]+) -> ([0-9.]+) \| generated=6 toks", output)
        if not result or not 0 <= float(result[2]) < float(result[1]):
            sys.exit("Expected decreasing loss and six generated tokens.")

        source = project / "app" / "main.blood"
        source.write_text("// User changes\n", encoding="utf-8")
        retry = subprocess.run(create, cwd=ROOT, capture_output=True)
        if not retry.returncode or source.read_text(encoding="utf-8") != "// User changes\n":
            sys.exit("The generator must refuse to overwrite an existing project.")


if __name__ == "__main__":
    main()
