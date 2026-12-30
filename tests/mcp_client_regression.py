"""Exercise MCP errors and recovery over a single stdio session. No model download required."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def check(binary: Path) -> None:
    requests = [
        ("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                        "clientInfo": {"name": "test", "version": "1"}}),
        ("tools/list", {}),
    ]
    cases = [
        ("marrow_inspect", {"model_path": "missing.gguf"}, "GGUF"),
        ("marrow_inspect", {"model_path": 2}, "model_path"),
        ("marrow_fit", {}, "model_path"),
        ("marrow_fit", {"model_path": "missing.gguf", "max_seq": "256"}, "max_seq"),
        ("marrow_fit", {"model_path": "missing.gguf", "max_seq": -1}, "max_seq"),
        ("marrow_fit", {"model_path": "missing.gguf", "max_seq": 0}, "max_seq"),
        ("marrow_generate", {}, "model_path"),
        ("marrow_generate", {"model_path": "x"}, "tokenizer_path"),
        ("marrow_generate", {"model_path": "x", "tokenizer_path": "y"}, "prompt"),
        ("marrow_quantize", {"model_path": "missing.gguf"}, "out_path"),
        ("marrow_quantize", {"model_path": "x", "out_path": "y", "mode": "fp16"}, "mode"),
        ("marrow_quantize", {"model_path": "x", "out_path": "y", "group_size": 0}, "group_size"),
        ("marrow_inspect", [], "arguments"),
        ('unknown "name"', {}, "unknown"),
    ]
    base = {"model_path": "x", "tokenizer_path": "y", "prompt": "hello"}
    for invalid in (0, -1, "1", 4097, False):
        cases.append(("marrow_generate", {**base, "max_tokens": invalid}, "max_tokens"))
    cases.append(("marrow_generate", {**base, "max_seq": 128, "max_tokens": 129}, "max_tokens"))
    cases.append(("marrow_generate", {**base, "json_schema": []}, "json_schema"))
    cases.append(("marrow_generate", {**base, "json_schema": "{"}, "json_schema"))
    cases.append(("marrow_generate", base, "tokenizer"))
    for name, arguments, _ in cases:
        requests.append(("tools/call", {"name": name, "arguments": arguments}))
    requests.append(("ping", {}))
    filename = "Đường dẫn thử.bin"
    requests.append(("tools/call", {"name": "marrow_inspect", "arguments": {"model_path": filename}}))
    lines = [json.dumps({"jsonrpc": "2.0", "id": str(i), "method": method, "params": params},
                        ensure_ascii=False) for i, (method, params) in enumerate(requests)]
    lines.insert(1, '{"jsonrpc":"2.0","method":"notifications/initialized"}')
    with TemporaryDirectory() as temp:
        (Path(temp) / filename).write_bytes(b"test")
        proc = subprocess.run([str(binary)], input="\n".join(lines) + "\n", text=True, encoding="utf-8",
                              cwd=temp, capture_output=True, check=True, timeout=20)
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [r["id"] for r in replies] == list(map(str, range(len(requests))))
    assert replies[0]["result"]["serverInfo"]["name"] == "marrow-mcp"
    assert len(replies[1]["result"]["tools"]) >= 5
    for response, (_, _, expected) in zip(replies[2:], cases):
        result = response["result"]
        assert result["isError"], response
        payload = json.loads(result["content"][0]["text"])
        assert payload["status"] == "error" and expected in payload["error"], response
    assert replies[-2]["result"] == {}
    ok = replies[-1]["result"]
    assert not ok["isError"] and json.loads(ok["content"][0]["text"]) == {"status": "ok", "bytes": 4}
    print(f"OK: {len(cases)} error cases, ping and successful Unicode read in one MCP session")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    check(parser.parse_args().binary.resolve())
