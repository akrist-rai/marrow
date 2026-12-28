# Quickstart Example

This example trains a two-layer MLP with `AdamW` over 20 steps and saves and reloads its weights through `safetensors` in memory.

## Run from the repository root

```bash
blood run --release marrow_quickstart.main
```

The binary prints the initial loss, final loss, and exported byte size.

```text
marrow quickstart ok | loss 0.33192 -> 0.00223 | safetensors=495 bytes
```

## Change the network

The input has four features. Change `8u64` to widen the hidden layer. `Sequential.build` infers the input width of the next layer.

```blood
let model = marrow_nn.Sequential.build(mut ctx, mut reg, "model", 4u64, [
    .Linear { width: 8u64 },
    .Relu,
    .Linear { width: 2u64 },
])?
```

The [training loop](main.blood) uses `opt.backward_step(mut ctx, mut tape, loss)?` with AdamW. SGD supports the same call. It clears previous gradients, runs backpropagation, clears the tape and updates the weights. The return value is the loss before the update. For gradient accumulation or clipping, call `zero_grad`, `backward` and `step` separately.

The checkpoint stores `0.weight`, `0.bias`, `2.weight` and `2.bias`. ReLU occupies position 1 and owns no parameters.
