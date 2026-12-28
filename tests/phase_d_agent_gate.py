"""End-to-end verification gate for Wave D: deterministic replay, JSON auto-fix, CoW paged KV fork, OpenAI tools grammar, and zero-Python MCP server."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import phase_b1_llm_gate as b1  # noqa: E402


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def http_get_json(url: str, timeout: float = 15.0) -> tuple[int, dict]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return int(response.status), json.loads(response.read().decode("utf-8"))


def http_post_json(url: str, payload: dict, timeout: float = 60.0) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return int(response.status), json.loads(response.read().decode("utf-8"))


def wait_for_ready(base_url: str, proc: subprocess.Popen, timeout: float = 45.0) -> dict:
    deadline = time.time() + timeout
    last_error = None
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"marrow_serve exited early with code {proc.returncode}")
        try:
            code, data = http_get_json(f"{base_url}/health", timeout=3.0)
            if code == 200 and data.get("status") == "ok":
                return data
        except Exception as exc:
            last_error = exc
            time.sleep(0.25)
    raise RuntimeError(f"marrow_serve failed to become ready: {last_error}")


def main() -> int:
    suffix = ".exe" if os.name == "nt" else ""
    run_exe = ROOT / "build" / f"marrow_run{suffix}"
    serve_exe = ROOT / "build" / f"marrow_serve{suffix}"
    mcp_exe = ROOT / "build" / f"marrow_mcp{suffix}"
    for exe_path in (run_exe, serve_exe, mcp_exe):
        assert exe_path.exists(), f"missing {exe_path}"

    gguf_path = b1.find_gguf_path()
    qwen_dir = b1.find_qwen3_dir()
    tok_path = qwen_dir / "tokenizer.json"
    env = dict(os.environ)
    env["MARROW_CUDA_CUBIN"] = str(ROOT / "build" / "marrow_cuda_train_ops.cubin")
    receipt: dict = {"status": "fail"}

    # 1. Structured JSON auto-fix on invalid flag.
    bad_proc = subprocess.run(
        [str(run_exe), "generate", str(gguf_path), "--prompt", "hi", "--kv-dtype", "invalid", "--json"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bad_proc.returncode != 0
    bad_json = json.loads(bad_proc.stderr.strip().splitlines()[-1])
    assert bad_json.get("suggested_fix"), f"missing suggested_fix: {bad_json}"
    print("AUTO_FIX:", bad_json["suggested_fix"])
    receipt["json_auto_fix"] = bad_json["suggested_fix"]

    # 2. Deterministic replay invariance.
    det_cmd = [
        str(run_exe),
        "generate",
        str(gguf_path),
        "--tokenizer",
        str(tok_path),
        "--prompt",
        "The capital of France is",
        "--max-tokens",
        "16",
        "--kv-dtype",
        "fp16",
        "--deterministic",
        "--json",
    ]
    run1 = json.loads(subprocess.run(det_cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60, check=True).stdout.strip().splitlines()[-1])
    run2 = json.loads(subprocess.run(det_cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60, check=True).stdout.strip().splitlines()[-1])
    assert run1["deterministic"] is True
    assert run1["token_ids"] == run2["token_ids"]
    assert run1["token_digest"] == run2["token_digest"]
    print("DETERMINISTIC:", run1["token_digest"], "tokens:", len(run1["token_ids"]))
    receipt["deterministic"] = {"digest": run1["token_digest"], "tokens": len(run1["token_ids"])}

    # 3. marrow_serve: CoW paged KV forking + OpenAI tools grammar.
    port = find_free_port()
    base = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        [str(serve_exe), str(gguf_path), "--tokenizer", str(tok_path), "--host", "127.0.0.1", "--port", str(port), "--max-seq", "2048", "--kv-dtype", "fp16"],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        health = wait_for_ready(base, server)
        assert health.get("paged_batch") is True

        # Advance slot 0 past 1 full page (20 tokens -> 2 physical pages: page 0 full [0..15], page 1 active [16..19]).
        token = 10
        for _step in range(20):
            _, step_data = http_post_json(f"{base}/v1/batch_decode", {"tokens": [token], "slots": [0]})
            token = int(step_data["argmax_tokens"][0])
        assert int(step_data["pages_used"]) == 2, f"expected 2 pages after 20 tokens, got {step_data}"

        # Fork slot 0 -> 1, 2, 3: zero extra physical pages!
        for dst_slot in (1, 2, 3):
            _, fork_data = http_post_json(f"{base}/v1/batch_fork", {"src_slot": 0, "dst_slot": dst_slot})
            assert int(fork_data["slot_pos"]) == 20
            assert int(fork_data["pages_used"]) == 2, f"fork copied pages unexpectedly: {fork_data}"
        print("COW_FORK_SHARED: pages_used=2 across 4 slots (pos=20)")

        # Step all 4 branches with distinct tokens: only tail page copies via CoW (2 -> 5 pages, NOT 8!).
        _, div_data = http_post_json(f"{base}/v1/batch_decode", {"tokens": [11, 22, 33, 44], "slots": [0, 1, 2, 3]})
        assert int(div_data["pages_used"]) == 5, f"expected 5 pages after CoW tail split, got {div_data}"
        print("COW_FORK_SPLIT:", div_data)
        receipt["cow_fork"] = {"shared_pages": 2, "after_split_pages": div_data["pages_used"], "total_pages": div_data["total_pages"]}

        # OpenAI tools constrained call.
        tools_payload = {
            "model": "qwen3",
            "messages": [{"role": "user", "content": "Call get_weather for city Paris."}],
            "max_tokens": 32,
            "temperature": 0.0,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
        }
        status_t, tool_resp = http_post_json(f"{base}/v1/chat/completions", tools_payload)
        tool_text = tool_resp["choices"][0]["message"]["content"]
        print("TOOLS_GRAMMAR:", status_t, repr(tool_text))
        parsed_tool = json.loads(tool_text)
        assert parsed_tool["name"] == "get_weather"
        assert isinstance(parsed_tool["arguments"]["city"], str)
        receipt["tools_grammar"] = parsed_tool
    finally:
        server.terminate()
        try:
            server.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5.0)

    # 4. Zero-Python native MCP stdio server.
    mcp_requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "marrow_info", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "marrow_fit", "arguments": {"model_path": str(gguf_path), "max_seq": 4096}}},
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "marrow_generate",
                "arguments": {
                    "model_path": str(gguf_path),
                    "tokenizer_path": str(tok_path),
                    "prompt": "The capital of France is",
                    "max_tokens": 6,
                },
            },
        },
    ]
    mcp_stdin = "\n".join(json.dumps(item) for item in mcp_requests) + "\n"
    mcp_proc = subprocess.run([str(mcp_exe)], input=mcp_stdin, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=90)
    assert mcp_proc.returncode == 0, f"mcp failed: {mcp_proc.stderr}"
    mcp_lines = [json.loads(line) for line in mcp_proc.stdout.strip().splitlines() if line.strip()]
    assert len(mcp_lines) == 5, f"expected 5 MCP replies, got {len(mcp_lines)}: {mcp_proc.stdout}"
    assert mcp_lines[0]["result"]["serverInfo"]["name"] == "marrow-mcp"
    tool_names = [tool["name"] for tool in mcp_lines[1]["result"]["tools"]]
    assert len(tool_names) >= 5 and "marrow_fit" in tool_names and "marrow_generate" in tool_names
    info_obj = json.loads(mcp_lines[2]["result"]["content"][0]["text"])
    fit_obj = json.loads(mcp_lines[3]["result"]["content"][0]["text"])
    gen_obj = json.loads(mcp_lines[4]["result"]["content"][0]["text"])
    assert info_obj["unsafe_count"] == 0 and info_obj["core_caps"] == []
    assert fit_obj["status"] == "ok" and fit_obj["fits"] is True
    assert gen_obj["status"] == "ok" and "paris" in gen_obj["text"].lower()
    print("MCP:", tool_names, "gen:", repr(gen_obj["text"]))
    receipt["mcp"] = {"tools": tool_names, "info": info_obj, "fit": fit_obj, "gen_text": gen_obj["text"]}

    receipt["status"] = "pass"
    if isinstance(receipt.get("json_auto_fix"), str):
        receipt["json_auto_fix"] = receipt["json_auto_fix"].replace(str(gguf_path), "<model.gguf>")
    out_path = ROOT / "results" / "d_agent_pc.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"PASS -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
