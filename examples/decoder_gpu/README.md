# Train a decoder on Metal or CUDA

Run the same [Blood model and training loop](train.blood) on Apple Silicon or an NVIDIA GPU.

```sh
uv run --no-project python examples/decoder_gpu/run.py --verify
```

Put Blood on `PATH` or set `BLOOD_BIN`. Use the platform compiler configured for Blood. On CUDA, install the toolkit with `nvcc` and a compatible host compiler. The launcher builds missing or outdated training kernels. After switching GPU architectures, run `uv run --no-project python tools/build_cuda_train.py` to rebuild for the current device.

Python prepares an isolated Blood workspace, selects the backend and runs the binary. The training loop lives in Blood. The demo trains a two-block model in F32 and mixed FP16, copies the learned weights back to the original model, and runs cached greedy decoding. The printed token count includes the prompt.

`--verify` also compares a smaller model with the CPU implementation. It checks every weight and each loss after three F32 updates with different batches. It verifies that a rejected batch cannot reuse old data, a CPU edit prevents a stale download and closing twice is safe. Both runs check live device allocations.

## Change the architecture

In `build_lm`, change `depth` to add or remove independent blocks. Set `heads` and `kv_heads` to the same number for multi-head attention. Use one KV head for multi-query attention. For grouped queries, choose a KV head count that divides the query head count evenly.

```blood
marrow_nn.Sequential.build(mut ctx, mut reg, "lm", 128u64, [
    .Embedding { vocab: 32u64 },
    .CausalStack { depth: 2u64, hidden: 256u64, heads: 4u64, kv_heads: 2u64 },
    .RMSNorm,
    .Projection { width: 32u64 },
])?
```

## Train on a continuous token stream

```blood
let opt = marrow_nn.DecoderAdamW.with_lr(0.001f32)
let fit = model.fit_tokens(mut ctx, reg, ids, batch, seq_len, epochs, opt)?
```

Use a flat array of token IDs. Each batch consumes `batch * seq_len` adjacent pairs. The last label of one batch becomes the first input of the next. Attention resets at each row. For independent documents, use the row-based API below.

The report contains `first_loss`, `last_loss`, `updates` and `unused_pairs`. The last field counts the pairs left over in each epoch. The method requires one full batch, keeps AdamW moments across epochs and copies the trained weights back at the end. It releases device buffers on success and on errors. An invalid batch or gradient overflow ends the run before weights are copied back. Each new call starts a fresh optimizer.

## Keep the optimizer across streams

Use the same trainer to train on a second stream at a different learning rate. Both calls reuse the GPU weights and AdamW moments. Each call validates all IDs in the full batches before updating. No label crosses from the first stream to the next.

```blood
let trainer = model.trainer(ctx, reg, batch, seq_len)?
let opt = marrow_nn.DecoderAdamW.with_lr(0.001f32)
let first = trainer.fit_tokens(mut ctx, first_ids, 2u64, opt)?
opt.lr = 0.0003f32
let next = trainer.fit_tokens(mut ctx, next_ids, 1u64, opt)?
trainer.sync_weights(mut ctx)?
trainer.close()?
```

The two reports count updates in their respective calls. `trainer.updates()` counts all successful updates since construction. To continue a single corpus across chunks, carry the final consumed token into the next chunk along with any unused tail. If a step overflows, earlier successful updates remain on the device. Close the trainer on error as well.

## Control individual updates

Create a trainer once with `model.trainer(ctx, reg, batch, seq_len)`. For next-token prediction, pass a flat array with `batch` rows of `seq_len + 1` IDs. For example, two rows of three tokens each give two training positions per row.

```blood
let windows = [1i64, 2i64, 3i64, 10i64, 11i64, 12i64]
let opt = marrow_nn.DecoderAdamW.with_lr(0.001f32)
let loss = trainer.train_next(mut ctx, windows, opt)?
```

The first row predicts `[2, 3]` and the second predicts `[11, 12]`. Use `set_windows` once for repeated updates on the same data. A malformed row or an out-of-range label invalidates the previous batch.

For explicit labels, pass flattened input IDs and next-token labels in batch-major order. Both arrays must contain exactly `batch * seq_len` values. Token IDs range from zero through `vocab - 1`.

```blood
let opt = marrow_nn.DecoderAdamW.with_lr(0.001f32)
let loss = trainer.train_batch(mut ctx, inputs, targets, opt)?
```

For multiple updates on a resident batch, call `set_batch` once and `step` for each update. A nonfinite gradient returns `.None` and leaves the optimizer step unchanged. Reduce `opt.loss_scale` before retrying if mixed precision overflows.

Use `trainer.sync_weights(mut ctx)` before CPU evaluation or saving a checkpoint. It copies weights only. The GPU retains AdamW moments until `trainer.close()`. Close the trainer on success and on errors. Create a new trainer after changing the model or batch shape.

The supported stack is an embedding, one or more matching causal GQA or MHA blocks, RMSNorm and a bias-free vocabulary projection. All weights must be distinct trainable F32 CPU tensors. The planner rejects frozen or tied parameters, hooks and unsupported layers before allocating device buffers.

## Decode on GPU with a static KV cache

Put the model in eval mode, then open a resident generator in F32, FP16, INT8 per-channel or INT4 group-wise precision.

```blood
reg.eval(model.mod_id)
let cfg = marrow_nn.GenerateConfig.greedy(64u64)
let gen = model.generator(ctx, reg, 128u64, true)?
let tokens = gen.generate([1i64, 2i64], cfg)?
gen.close()?
```

Use `model.generator_int8(ctx, reg, max_seq)` for per-channel INT8 weights or `model.generator_int4(ctx, reg, max_seq, 64u64)` for group-wise INT4 weights. Each session preallocates static `[kv_heads, max_seq, head_dim]` buffers on device and writes rotated keys and values in place. Attention shares grouped KV heads directly without copying sequence history. Close the generator when finished to return all device buffers to the pool.
