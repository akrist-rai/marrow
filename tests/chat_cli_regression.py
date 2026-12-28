"""Pipe real turns to a CPU CLI using a local SmolLM2-135M-Instruct-Q4_K_M.gguf."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def run_suite(exe: Path, model: Path) -> None:
    def run(cmd: str, *args: str, data: str = "", seq: int = 128, limit: int | None = 3):
        flags = [str(exe), cmd, str(model), "--device", "cpu", "--deterministic", "--max-seq", str(seq)]
        if limit is not None:
            flags.extend(["--max-tokens", str(limit)])
        return subprocess.run([*flags, *args], input=data, text=True, capture_output=True, encoding="utf-8", timeout=60)

    for seq, status in ((0, 2), (128, 0)):
        fit = subprocess.run([str(exe), "fit", str(model), "--vram-mb", "5", "--max-seq", str(seq), "--json"],
                             capture_output=True, timeout=30)
        assert fit.returncode == status
        info = json.loads(fit.stderr if status else fit.stdout)
        if status:
            assert "--max-seq" in info["message"]
        else:
            assert not info["fits"] and info["max_seq"] == seq
            assert info["weight_layout"] == "packed_gguf" and info["weight_bytes"] == 106322688

    piped = run("chat", "--json", data="Hi\n/reset\nHi\n/exit\nignored\n")
    assert piped.returncode == 0 and not piped.stderr
    turns = [json.loads(line) for line in piped.stdout.splitlines()]
    assert len(turns) == 2 and turns[0]["prompt_tokens"] == 31
    assert turns[0]["token_ids"] == turns[1]["token_ids"]
    single = run("generate", "--json", "--prompt", "Hi")
    assert json.loads(single.stdout)["token_ids"] == turns[0]["token_ids"]
    zero = run("generate", "--json", "--prompt", "Hi", "--device", "cuda", "--gpu-layers", "0")
    assert zero.returncode == 0
    assert json.loads(zero.stdout)["device"] == "cpu"
    assert json.loads(zero.stdout)["token_ids"] == turns[0]["token_ids"]
    for layers in ("", "-1", "no", "18446744073709551615", "18446744073709551616", "1"):
        invalid = run("generate", "--json", "--prompt", "Hi", "--gpu-layers", layers)
        assert invalid.returncode == 2 and not invalid.stdout
        assert "--gpu-layers" in json.loads(invalid.stderr)["message"]
    for command in ("chat", "generate"):
        prompt_flags = ("--prompt", "Hi") if command == "generate" else ()
        invalid = run(command, "--json", "--speculative", "ngram", *prompt_flags)
        assert invalid.returncode == 2 and not invalid.stdout
        assert "--speculative" in json.loads(invalid.stderr)["message"]
    for flag in ("--temp", "--repeat-penalty", "--presence-penalty", "--frequency-penalty"):
        invalid = subprocess.run(
            [str(exe), "generate", str(model), "--json", "--prompt", "Hi", "--device", "cpu",
             "--speculative", "ngram", flag, "0.5"],
            capture_output=True, timeout=30,
        )
        assert invalid.returncode == 2 and not invalid.stdout
        assert "greedy" in json.loads(invalid.stderr)["message"]
    bench = run("chat", "--bench", data="Hi")
    assert json.loads(bench.stdout)["token_ids"] == turns[0]["token_ids"]
    rejected = run("chat", "--json", "--prompt", "Hi")
    assert rejected.returncode == 2 and not rejected.stdout
    assert "generate" in json.loads(rejected.stderr)["suggested_fix"]
    prompt = "What is the capital of France? Answer with only the city name."
    overflow = run("generate", "--prompt", prompt, "--stream", seq=45, limit=5)
    assert overflow.returncode == 2 and not overflow.stdout
    assert "--max-seq" in overflow.stderr and "48" in overflow.stderr
    boundary = run("generate", "--prompt", prompt, "--json", seq=48, limit=5)
    assert json.loads(boundary.stdout)["text"] == "The capital of France is"
    default = run("generate", "--prompt", prompt, "--json", seq=45, limit=None)
    assert json.loads(default.stdout)["generated_tokens"] == 2
    conversation = "Remember the word mango.\nWhich word?\n/reset\nHi\n/quit\n"
    recovered = run("chat", "--json", seq=48, data=conversation)
    assert recovered.returncode == 2 and "--max-seq" in json.loads(recovered.stderr)["message"]
    answers = [json.loads(line) for line in recovered.stdout.splitlines()]
    assert [answer["prompt_tokens"] for answer in answers] == [35, 31]
    assert answers[1]["token_ids"] == turns[0]["token_ids"]
    # Retrying without /reset must keep earlier messages and drop the rejected one.
    data = "Hi\n" + " too long" * 45 + "\nHi\n"
    retried = run("chat", "--json", seq=64, data=data)
    assert retried.returncode == 2 and "/reset" in json.loads(retried.stderr)["suggested_fix"]
    replies = [json.loads(line) for line in retried.stdout.splitlines()]
    clean = run("chat", "--json", seq=64, data="Hi\nHi\n")
    expected = [json.loads(line) for line in clean.stdout.splitlines()]
    assert len(replies) == len(expected) == 2
    assert replies[1]["prompt_tokens"] == expected[1]["prompt_tokens"] > 31
    assert replies[1]["token_ids"] == expected[1]["token_ids"]
    print("PASS chat JSONL, reset, EOF, prompt validation, context limits and recovery")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_suite(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
