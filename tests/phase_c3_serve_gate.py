"""End-to-end verification gate for Wave C3: marrow_serve HTTP/SSE, json_schema, prefix cache, paged batch decode."""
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
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict, timeout: float = 60.0) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def http_post_sse(url: str, payload: dict, timeout: float = 60.0) -> tuple[int, list[str]]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    lines: list[str] = []
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        status = int(resp.status)
        raw = resp.read().decode("utf-8", errors="replace")
        for ln in raw.splitlines():
            if ln.startswith("data:"):
                lines.append(ln.strip())
    return status, lines


def wait_for_ready(base_url: str, proc: subprocess.Popen, timeout: float = 45.0) -> dict:
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"marrow_serve exited early with code {proc.returncode}")
        try:
            code, data = http_get_json(f"{base_url}/health", timeout=3.0)
            if code == 200 and data.get("status") == "ok":
                return data
        except Exception as exc:
            last_err = exc
            time.sleep(0.25)
    raise RuntimeError(f"marrow_serve failed to become ready: {last_err}")


def main() -> int:
    exe = ROOT / "build" / ("marrow_serve.exe" if os.name == "nt" else "marrow_serve")
    if not exe.exists():
        print(f"MISSING {exe}")
        return 1
    gguf_path = b1.find_gguf_path()
    qwen_dir = b1.find_qwen3_dir()
    tok_path = qwen_dir / "tokenizer.json"
    if not gguf_path.exists() or not tok_path.exists():
        print("SKIP: local Qwen3-0.6B GGUF or tokenizer.json not found")
        return 0

    port = find_free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        str(exe),
        str(gguf_path),
        "--tokenizer",
        str(tok_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-seq",
        "2048",
        "--kv-dtype",
        "fp16",
    ]
    env = dict(os.environ)
    env["MARROW_CUDA_CUBIN"] = str(ROOT / "build" / "marrow_cuda_train_ops.cubin")
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    receipt: dict = {"status": "fail", "port": port}
    try:
        health = wait_for_ready(base, proc)
        print("HEALTH:", health)
        assert health.get("status") == "ok"
        assert health.get("paged_batch") is True
        receipt["health"] = health

        st_m, models = http_get_json(f"{base}/v1/models")
        print("MODELS:", st_m, models)
        assert st_m == 200 and len(models.get("data", [])) >= 1
        receipt["models"] = models

        st_c, chat = http_post_json(
            f"{base}/v1/chat/completions",
            {
                "model": "qwen3",
                "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
                "max_tokens": 96,
                "temperature": 0.0,
            },
        )
        content = chat["choices"][0]["message"]["content"]
        print("CHAT:", st_c, repr(content), chat.get("timings"))
        assert st_c == 200 and "paris" in content.lower()
        receipt["chat_non_stream"] = {
            "content": content,
            "usage": chat.get("usage"),
            "timings": chat.get("timings"),
        }

        st_s, sse_lines = http_post_sse(
            f"{base}/v1/chat/completions",
            {
                "model": "qwen3",
                "messages": [{"role": "user", "content": "Say hello briefly."}],
                "max_tokens": 12,
                "temperature": 0.0,
                "stream": True,
            },
        )
        print("SSE lines:", st_s, len(sse_lines), sse_lines[-1] if sse_lines else None)
        assert st_s == 200
        assert len(sse_lines) >= 2
        assert sse_lines[-1] == "data: [DONE]"
        receipt["sse_chunks"] = len(sse_lines) - 1

        schema = {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "country": {"type": "string"},
            },
            "required": ["city", "country"],
            "additionalProperties": False,
        }
        st_j, jchat = http_post_json(
            f"{base}/v1/chat/completions",
            {
                "model": "qwen3",
                "messages": [{"role": "user", "content": "Return city Paris and country France as JSON."}],
                "max_tokens": 32,
                "temperature": 0.0,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "city_info", "schema": schema},
                },
            },
        )
        jtext = jchat["choices"][0]["message"]["content"]
        print("JSON_SCHEMA:", st_j, repr(jtext))
        assert st_j == 200
        parsed = json.loads(jtext)
        assert set(parsed.keys()) == {"city", "country"}
        assert isinstance(parsed["city"], str) and isinstance(parsed["country"], str)
        receipt["json_schema"] = {"raw": jtext, "parsed": parsed}

        shared_sys = " ".join([
            "You are a concise geography and science assistant who answers accurately with short factual sentences."
            for _ in range(18)
        ])
        st_p1, p1 = http_post_json(
            f"{base}/v1/chat/completions",
            {
                "model": "qwen3",
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": "Name the capital of Japan."},
                ],
                "max_tokens": 8,
                "temperature": 0.0,
            },
        )
        st_p2, p2 = http_post_json(
            f"{base}/v1/chat/completions",
            {
                "model": "qwen3",
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": "Name the capital of Italy."},
                ],
                "max_tokens": 8,
                "temperature": 0.0,
            },
        )
        t1_ttft = float(p1["timings"]["ttft_ms"])
        t2_ttft = float(p2["timings"]["ttft_ms"])
        t2_cached = int(p2["usage"]["cached_tokens"])
        print(f"PREFIX: turn1_ttft={t1_ttft:.2f}ms turn2_ttft={t2_ttft:.2f}ms turn2_cached={t2_cached}")
        assert st_p1 == 200 and st_p2 == 200
        assert t2_cached > 0
        assert t2_ttft < t1_ttft
        _, health2 = http_get_json(f"{base}/health")
        assert int(health2.get("prefix_cache_hits", 0)) >= 1
        receipt["prefix_cache"] = {
            "turn1_ttft_ms": t1_ttft,
            "turn2_ttft_ms": t2_ttft,
            "turn2_cached_tokens": t2_cached,
            "health_hits": health2.get("prefix_cache_hits"),
        }

        st_b1, b1_res = http_post_json(
            f"{base}/v1/batch_decode",
            {"tokens": [10, 20, 30, 40], "slots": [0, 1, 2, 3]},
        )
        st_b2, b2_res = http_post_json(
            f"{base}/v1/batch_decode",
            {"tokens": b1_res["argmax_tokens"], "slots": [0, 1, 2, 3]},
        )
        print("BATCH:", st_b1, b1_res, "STEP2:", b2_res)
        assert st_b1 == 200 and st_b2 == 200
        assert len(b2_res["argmax_tokens"]) == 4
        assert int(b2_res["pages_used"]) == 4
        receipt["paged_batch"] = {"step1": b1_res, "step2": b2_res}

        st_e, emb = http_post_json(
            f"{base}/v1/embeddings",
            {"model": "qwen3", "input": "hello marrow"},
        )
        vec = emb["data"][0]["embedding"]
        print("EMBED:", st_e, len(vec))
        assert st_e == 200 and len(vec) > 0
        assert all(isinstance(v, (int, float)) for v in vec)
        receipt["embeddings_len"] = len(vec)

        receipt["status"] = "pass"
        out_path = ROOT / "results" / "c3_serve_pc.json"
        out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"PASS -> {out_path}")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


if __name__ == "__main__":
    raise SystemExit(main())
