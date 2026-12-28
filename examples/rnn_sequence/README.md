# RNN Sequence Classifier Example

This example trains an `LSTM` sequence classifier with `clip_grad_norm_` and `AdamW` on synthetic batches.

## Run from the repository root

```bash
blood run --release marrow_rnn_sequence.main
```

The binary prints decreasing cross-entropy loss across 15 steps.

```text
marrow rnn_sequence ok | loss 1.12225 -> 0.00425
```
