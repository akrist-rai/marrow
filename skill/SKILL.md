---
name: marrow
description: Build, train, inspect, quantize, chat, serve, and run zero-capability ML models and LLMs with marrow (Blood v0.0.24).
---

# marrow

AI-agent-native ML and inference runtime in Blood (`v0.0.24`): zero CPython, `0 unsafe` in `.blood` code, and `caps: []` across all 7 pure core packages.

## Daily Commands

| Goal | Command |
| --- | --- |
| Check GPU, VRAM, models, sandbox | `marrow_run doctor` (add `--json` for agents) |
| List locally cached models | `marrow_run models` (alias `ls`, `--json`) |
| Interactive multi-turn chat | `marrow_run chat qwen3.5-35b-a3b --no-think` |
| Single-turn streaming generate | `marrow_run generate qwen3.5-9b --prompt "..." --no-think` |
| Direct Qwen3.5/MoE DeltaNet CLI | `marrow_run hybrid qwen3.5-9b --bench --json` |
| Check VRAM fit plan | `marrow_run fit <name\|path> --json` |
| Fine-tune with GPU QLoRA | `marrow_run finetune <hf_dir> --data sft.jsonl --out adapter --qlora --pack --bf16` |
| Merge LoRA adapter | `marrow_run merge-lora <base_hf_dir> --adapter adapter --out merged` |
| Evaluate perplexity / quantize | `marrow_run perplexity <model> --file eval.txt --json` / `marrow_run quantize <model> --out out.safetensors --mode i8\|i4 --json` |
| Serve OpenAI HTTP/SSE | `marrow_serve <model> --host 127.0.0.1 --port 8080 --kv-dtype fp16` |
| Start zero-Python MCP server | `marrow_mcp` |

Short names resolve automatically against `MARROW_MODEL_DIR`, `~/.cache/models`, `~/.cache/marrow_hf`, and `~/.cache/huggingface/hub`. `generate` and `chat` auto-route `qwen35` and `qwen35moe` GGUFs to the native CUDA DeltaNet + AVX2 multithreaded MoE engine.

## Modular Recipes

Read only the recipe matching your task:

- **Custom models, Model Zoo, GPU training & QLoRA** (`ModelCtx`, `GraphBuilder`, `CheckpointRunner`, `ResNet`, `ConvNeXt`, `ViT`, `UNet`, `CausalLM`, `MoELM`): [recipes/custom-models-and-training.md](recipes/custom-models-and-training.md)
- **Daily inference, Qwen3.5 hybrid/MoE, serving, MCP & AOT**: [recipes/inference-hybrid-and-serving.md](recipes/inference-hybrid-and-serving.md)
- **Blood v0.0.24 idioms, build/cubin commands, Mac offload & debugging**: [recipes/troubleshooting-and-blood-idioms.md](recipes/troubleshooting-and-blood-idioms.md)
- **Compact API signatures**: [marrow.sig](marrow.sig)

## Capability Sandbox Map

| Package | `caps` | Role |
| --- | --- | --- |
| `marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_io`, `marrow_tokenizer`, `marrow_grammar` | `[]` | Pure tensor, autograd, layers, DSL, Model Zoo, parsers, BPE tokenizer, grammar |
| `marrow_cpu_mt` | `[.Scheduler]` | Multi-threaded CPU execution (`--threads N`) |
| `marrow_cblas`, `marrow_cuda`, `marrow_metal`, `marrow_py` | opt-in FFI | Hardware acceleration, CUDA DeltaNet/dp4a, Metal 4 NAX, DLPack C ABI |
| `marrow_serve` / `tools/marrow_serve` | `[.Net, .Fs, .Stdio, .Env, .Scheduler]` | OpenAI HTTP/SSE, CoW paged KV fork, `tools` grammar |
| `marrow_hub` / `tools/marrow_hub` | `[.Fs, .Env, .Process]` | `hf://org/repo:file` cached downloads |
| `tools/marrow_mcp` | `[.Stdio, .Fs, .Env, .Scheduler]` | Zero-Python JSON-RPC 2.0 MCP server (no `.Net`, no `.Process`) |

## Workspace Verification

```sh
blood check --all-errors
blood test
uv run --no-project python tests/regression_guard.py
```

On Windows, set `BLOOD_CC` to `clang.exe`, put LLVM `bin` on `PATH`, and install global binaries + CUDA cubins with `scripts/install.ps1 -Global`.
