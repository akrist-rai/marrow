"""Run with an installed CLI and a local SmolLM2-135M-Instruct-Q4_K_M.gguf."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def run_suite(exe: Path, model: Path) -> None:
    question = "What is the capital of France? Answer with only the city name."

    def run(*flags: str, chat: bool = False, limit: int = 6) -> str:
        args = [str(exe), "chat" if chat else "generate", str(model), "--device", "cpu",
                "--deterministic", "--max-seq", "128", "--max-tokens", str(limit), *flags]
        if not chat:
            args.extend(["--prompt", question])
        result = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                                input=question + "\n/quit\n" if chat else None, timeout=60, check=True)
        return result.stdout

    full = "The capital of France is Paris"
    assert run() == full + "\n"
    for markers, expected in (
        (["France is"], "The capital of "),
        (["ri"], "The capital of France is Pa"),
        (["is", "ari"], "The capital of France "),
        (["ris", "ari"], "The capital of France is P"),
        (["The capital"], ""),
        (["France was", "Paris!"], full),
        ([], full),
    ):
        flags = [item for marker in markers for item in ("--stop", marker)]
        text = run("--stream", *flags)
        assert text == expected + "\n", (markers, repr(text), repr(expected))
    assert run("--stream", "--stop", "Paris.!", limit=12) == full + ".\n"
    assert run("--stop", "ris", "--stop", "ari") == "The capital of France is P\n"
    for mode in ("--json", "--bench"):
        info = json.loads(run("--stream", "--stop", "France is", mode))
        assert info["text"] == "The capital of " and info["generated_tokens"] == 5
    reply = run("--stream", "--stop", "France is", chat=True)
    assert "\n> The capital of \n" in reply and "France" not in reply, repr(reply)
    print("PASS streamed and buffered stops, overlaps, unmatched suffix, chat, JSON and bench")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_suite(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
