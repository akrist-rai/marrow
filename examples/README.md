# Examples

The default workspace includes five Blood programs. The [GPU decoder](decoder_gpu/README.md) runs separately with an opt-in CUDA or Metal backend.

| Example | Directory | What it demonstrates |
| --- | --- | --- |
| MLP quickstart | [quickstart](quickstart/README.md) | `Linear`, `AdamW`, and a `safetensors` round trip |
| Residual CNN | [cnn_resnet](cnn_resnet/README.md) | `Conv2d`, `BatchNorm2d`, skip connection, and `fuse_conv_bn_eval` |
| Sequence classifier | [rnn_sequence](rnn_sequence/README.md) | `LSTM`, `clip_grad_norm_`, and `AdamW` |
| Causal Transformer LM | [transformer_lm](transformer_lm/README.md) | `TransformerBlock` with RoPE, GQA, and `KVCache` greedy decoding |
| `.pt2` inference | [pt2_inference](pt2_inference/README.md) | Zero-CPython `.pt2` execution and Perfetto trace export |

## Run all five examples

1. Run the verification script from the repository root.

```bash
uv run --no-project --with torch --with numpy python tests/phase11_examples_gate.py
```

The script builds and runs all five examples and prints `PHASE 11 EXAMPLES GATE PASS (5/5)`.

## Run one example from the repository root

```bash
blood run --release marrow_quickstart.main
blood run --release marrow_cnn_resnet.main
blood run --release marrow_rnn_sequence.main
blood run --release marrow_transformer_lm.main
```

For [inference](pt2_inference/README.md), pass an exported model and its NumPy input after `--`.

```bash
blood run --release marrow_pt2_inference.main -- model.pt2 input.npy
```
