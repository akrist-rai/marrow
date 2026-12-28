# Residual CNN Example

This example trains a small residual CNN on synthetic images and verifies `Conv2d` plus `BatchNorm2d` folding in eval mode.

## Run from the repository root

```bash
blood run --release marrow_cnn_resnet.main
```

The binary prints decreasing cross-entropy loss and a fusion difference near zero.

```text
marrow cnn_resnet ok | loss 1.09840 -> 0.37876 | fused_bn_diff=0.0000012
```
