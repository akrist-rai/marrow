# Inference, Hybrid Qwen3.5/MoE, Serving, MCP, and AOT

## 1. Daily CLI Workflow

Run `marrow_run doctor --json` and `marrow_run models --json`. Replace example names with a unique local match or a path. Use [Hub](../../docs/model-hub.md) for downloads. Each pull fetches one file. Check that the tokenizer, configuration and all weight shards are present.

```sh
marrow_run fit qwen3.5-9b --json
marrow_run generate qwen3.5-9b --prompt "Explain gravity in one sentence." --no-think --max-tokens 64
marrow_run chat qwen3.5-35b-a3b --no-think --system "Answer concisely."
```

Use `marrow_run generate --help` and `marrow_run hybrid --help` to check the active backend's options.

- `--no-think`: appends `<think>\n\n</think>\n` using native Qwen3.5 special token IDs (`248045`, `248046`, `248068`, `248069`) so answers start immediately.
- `--temp <F>`, `--top-k <K>`, `--top-p <P>`, `--seed <N>`: switch from greedy (`--temp 0`) to sampling.
- `--max-tokens <N>`, `--max-seq <T>`, `--ignore-eos`, `--json`, `--bench`.
- `--mtp-draft-k <K>`: enables native MTP draft-head speculative decode with exact DeltaNet state snapshot/rollback and `MtpAdaptiveGate` auto-disable.
- Standard chat accepts `/reset` and `/quit`. Hybrid commands include `/clear` (reset KV + DeltaNet state), `/think` (toggle thinking), `/stats` (KV length, last tok/s, free VRAM), `/exit` or `/quit`.

With plain streaming, read generated text from stdout and diagnostics from stderr. For structured output, use `--json`. A generation constraint such as `--json-schema @schema.json` or `--grammar schema.json` (JSON Schema file) applies to the generated content.

### Weight and cache memory

1. Inspect `marrow_run fit MODEL --json`. Reduce `--max-seq` or use `--gpu-layers N` on supported decoders if memory is tight.
2. Quantize into a new file. Use `marrow_run quantize model.safetensors --mode i4 --group-size 64 --out weights.safetensors --json`.
3. Check the output with `marrow_hub inspect weights.safetensors`. Compare output quality on fixed prompts before changing the original model.

Current source supports GGUF output with `--mode q8_0`, `q4_0`, `q4_k` or `iq4_xs` and an `.gguf` destination. An optional `--imatrix PATH` supplies importance weights. On compatible GPU decoders, `--kv-dtype q4_0 --kv-quant-start 128` preserves an initial FP16 cache segment. This option changes the KV cache independently of weight quantization. MarrowSSD uses FP32 cache and CPU inference.

## 2. How Native Hybrid Qwen3.5 & Qwen3.5-MoE Work

`marrow_run generate|chat` automatically inspects `general.architecture` in GGUF headers and routes `qwen35` and `qwen35moe` models to the native hybrid engine (`tools/marrow_run/hybrid_cli.blood` + `pkg/marrow_cuda/marrow_hybrid_shim.c`):

- **Dense `Qwen3.5-9B-Q4_K_M.gguf`**: keeps `embed_tokens` in `Q4_K` on GPU (`h_embed_q4_k`, saves `3.50 GB` VRAM), runs batched `m=2..8` split-K `dp4a` GEMM for short prefills and `cublasLt` FP16 for `m > 8`, register-resident `h_gated_delta_net_seq_kd128_opt`, and `q8_0` KV cache (`16/16` parity, ~`48-50 tok/s` decode, ~`424 ms` `pp512` on RTX 3060).
- **MoE `Qwen3.5-35B-A3B-Q4_K_M.gguf` (`22.02 GB`, `256` experts, `top_k=8`)**: keeps `embed_tokens` in `Q8_0` on GPU (`h_embed_q8_0`, saves `1.50 GB` VRAM), keeps all 3D routed expert weights in host RAM (`0` expert VRAM), runs the router and gated shared expert on GPU, and evaluates selected experts with pure-C AVX2+FMA GGML `Q8_0`/`Q4_K`/`Q5_K`/`Q6_K` kernels across an SRWLOCK/pthread worker pool (`20-23 tok/s` decode on RTX 3060 + i7-14700KF).

## 3. OpenAI HTTP/SSE Server (`marrow_serve`)

```sh
marrow_serve qwen3-0.6b --host 127.0.0.1 --port 8080 --kv-dtype fp16
```

Check `GET /health`, then `GET /v1/models` before sending a prompt. For example, run these commands in a second Bash shell.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-0.6b","messages":[{"role":"user","content":"Hello"}],"max_tokens":16}'
```

Use the served model ID. For SSE, add `"stream":true` and use `curl -N`. Set `--api-key` and pass a bearer token for authenticated requests.

| Purpose | Routes |
| --- | --- |
| Generation | POST `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses` |
| Embeddings and token IDs | POST `/v1/embeddings`, `/v1/tokenize`, `/v1/detokenize` |
| Manage batches | POST `/v1/batch_decode`, `/v1/batch_fork`, `/v1/batch_reset` |
| Monitor | GET `/metrics`, `/health`, `/v1/models` |

Check [the request handlers](../../tools/marrow_serve/main.blood) before relying on a provider-specific field.

## 4. Zero-Python MCP Server (`marrow_mcp`)

`marrow_mcp` speaks JSON-RPC 2.0 over stdio with no Python, no `.Net`, and no `.Process`. Point any MCP client at `build/marrow_mcp` (or globally installed `marrow_mcp`). See [client setup and tool arguments](../../docs/agent-quickstart.md#connect-an-mcp-client).

## 5. `.pt2`, ONNX, and `marrow_aot.py` v3

```sh
marrow_run model.pt2 --inspect
marrow_run model.pt2 --device auto --in input.npy --out output.npy --bench --format json
marrow_run model.onnx --inspect
marrow_run model.onnx --device cpu --in input.npy --out output.npy --format json
uv run --no-project python tools/marrow_aot.py model.pt2 out.blood --target cuda
```

For Hugging Face downloads, use `marrow_hub` (`tools/marrow_hub`) which isolates `.Process` and `.Env` outside the pure core.
