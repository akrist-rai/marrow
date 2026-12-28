# Inference, Hybrid Qwen3.5/MoE, Serving, MCP, and AOT

## 1. Daily CLI Workflow

Run `marrow_run doctor` first to verify GPU backend, free VRAM, and cached model count. Run `marrow_run models` (alias `ls`) to list every local GGUF and Hugging Face model with its short name.

```sh
marrow_run doctor
marrow_run models
marrow_run generate qwen3.5-9b --prompt "Explain gravity in one sentence." --no-think --max-tokens 64
marrow_run chat qwen3.5-35b-a3b --no-think --system "Answer concisely."
```

Key flags for `generate`, `chat`, and `hybrid`:

- `--no-think`: appends `<think>\n\n</think>\n` using native Qwen3.5 special token IDs (`248045`, `248046`, `248068`, `248069`) so answers start immediately.
- `--temp <F>`, `--top-k <K>`, `--top-p <P>`, `--seed <N>`: switch from greedy (`--temp 0`) to sampling.
- `--max-tokens <N>`, `--max-seq <T>`, `--ignore-eos`, `--json`, `--bench`.
- `--mtp-draft-k <K>`: enables native MTP draft-head speculative decode with exact DeltaNet state snapshot/rollback and `MtpAdaptiveGate` auto-disable.
- Interactive chat slash commands: `/clear` (reset KV + DeltaNet state), `/think` (toggle thinking), `/stats` (KV length, last tok/s, free VRAM), `/exit` or `/quit`.

Stdout receives clean streamed model text (safe for piping). Loading time and perf summary (`[prefill ...ms | decode ... tok/s | N toks]`) print to stderr.

## 2. How Native Hybrid Qwen3.5 & Qwen3.5-MoE Work

`marrow_run generate|chat` automatically inspects `general.architecture` in GGUF headers and routes `qwen35` and `qwen35moe` models to the native hybrid engine (`tools/marrow_run/hybrid_cli.blood` + `pkg/marrow_cuda/marrow_hybrid_shim.c`):

- **Dense `Qwen3.5-9B-Q4_K_M.gguf`**: keeps `embed_tokens` in `Q4_K` on GPU (`h_embed_q4_k`, saves `3.50 GB` VRAM), runs batched `m=2..8` split-K `dp4a` GEMM for short prefills and `cublasLt` FP16 for `m > 8`, register-resident `h_gated_delta_net_seq_kd128_opt`, and `q8_0` KV cache (`16/16` parity, ~`48-50 tok/s` decode, ~`424 ms` `pp512` on RTX 3060).
- **MoE `Qwen3.5-35B-A3B-Q4_K_M.gguf` (`22.02 GB`, `256` experts, `top_k=8`)**: keeps `embed_tokens` in `Q8_0` on GPU (`h_embed_q8_0`, saves `1.50 GB` VRAM), keeps all 3D routed expert weights in host RAM (`0` expert VRAM), runs the router and gated shared expert on GPU, and evaluates selected experts with pure-C AVX2+FMA GGML `Q8_0`/`Q4_K`/`Q5_K`/`Q6_K` kernels across an SRWLOCK/pthread worker pool (`20-23 tok/s` decode on RTX 3060 + i7-14700KF).

## 3. OpenAI HTTP/SSE Server (`marrow_serve`)

```sh
marrow_serve qwen3-0.6b --host 127.0.0.1 --port 8080 --kv-dtype fp16
```

Routes: `OPTIONS *`, `GET /health`, `GET /metrics`, `GET /v1/models`, `POST /v1/chat/completions` (SSE, `seed`, `logprobs`, penalties, `stop`, OpenAI `tools` grammar, structured JSON schema), `POST /v1/embeddings` (L2-normalized), `POST /v1/batch_decode`, `POST /v1/batch_fork`, `POST /v1/batch_reset`.

## 4. Zero-Python MCP Server (`marrow_mcp`)

`marrow_mcp` speaks JSON-RPC 2.0 over stdio with no Python, no `.Net`, and no `.Process`. Point any MCP client at `build/marrow_mcp` (or globally installed `marrow_mcp`).

## 5. `.pt2`, ONNX, and `marrow_aot.py` v3

```sh
marrow_run model.pt2 --device auto --in input.npy --out output.npy --bench --format json
marrow_run model.pt2 --inspect
uv run --no-project python tools/marrow_aot.py model.pt2 out.blood --target cuda
```

For Hugging Face downloads, use `marrow_hub` (`tools/marrow_hub`) which isolates `.Process` and `.Env` outside the pure core.
