# Task 4 — Plan: Understanding ResNet (Residual Networks)

**Authors:** Amanda Sousa / Mariana Montoya / Yair Ulmayev

The assignment lets us either design a hybrid CNN/MLP network or "dive into one concept you wish to understand better". We chose the second option: learning how residual networks (ResNets) work and why they train better than plain deep CNNs.

## 1. The question

**Why do skip connections let networks get deeper and still train well?**

Stacking more layers should help, but in practice very deep "plain" CNNs train *worse* than shallower ones, even on the training images (the *degradation problem*). ResNet fixes this with one change: each block adds its input back to its output.

```text
plain block:     x → [conv → BN → ReLU → conv → BN] → ReLU → out
residual block:  x → [conv → BN → ReLU → conv → BN] → (+ x) → ReLU → out
                 └──────────── skip connection ───────────┘
```

- The block only has to learn a *correction* F(x) to its input. If a block is not useful, it can learn F(x) ≈ 0 and pass x through unchanged.
- The derivative of x + F(x) is 1 + F′(x). The "1" gives the gradient a direct path back to the early layers, so the learning signal does not fade.

## 2. Models

| Run | What it is | Why |
| --- | --- | --- |
| `resnet20` | CIFAR ResNet-20 (He et al., 2016): 1 conv + 3 stages × 3 residual blocks (16 → 32 → 64 channels) + global average pooling + FC, ~0.27M parameters | The model we want to understand |
| `plain20` | Exactly the same layers with the skip connections removed | Isolates the effect of the skip connections (key experiment) |
| `mlp` | Task 1 MLP, retrained with the protocol below | Fair comparison (cheap, ~5 min) |
| `cnn` | Task 1 CNN | Not retrained: reuses `figures/task2_run_baseline.json`, trained with exactly the same protocol |

Optional, only if time allows (ideally on Colab): `resnet56` vs `plain56`. The degradation problem is clearest at depth 56; at depth 20 the difference may be small, and that is still a valid result.

## 3. Training protocol (identical to Task 2)

- Same 45,000 / 5,000 stratified train/validation split (seed 42); test set used only at the end.
- 20 epochs, Adam, learning rate 0.0005, batch size 128, no weight decay, no augmentation.
- The original paper trains ResNet-20 with SGD and data augmentation and reaches ~91%. We keep the Task 2 settings so the comparison with our CNN and MLP is fair, so our accuracy will be lower.

## 4. Measurements

| Measure | Purpose |
| --- | --- |
| Train/validation loss and accuracy per epoch | Learning curves, as in Task 2 |
| Gradient norm of the first and last layer, per epoch | Shows the "gradient highway": the plain network's first layer should receive weaker gradients |
| Test accuracy, parameters, time per epoch, model size | Comparison with the MLP and CNN required by the assignment |

## 5. Script design — `src/task4_resnet.py` (no retraining needed to rerun)

```text
checkpoints/
  task4_<run>.pt          final trained weights (small: ~1 MB for ResNet-20, ~7 MB for the MLP)
  task4_<run>_last.pt     saved after every epoch, so an interrupted run resumes
figures/
  task4_run_<run>.json    curves, gradient norms, summary
```

For each run:

1. **Final checkpoint exists** → load it and skip training (only the test evaluation runs, in seconds).
2. **A `_last` checkpoint exists** (e.g. the laptop slept) → resume from the last finished epoch.
3. **Nothing exists** → train and save.

Options: `--plots-only` (never trains), `--force --runs resnet20` (deliberately retrain one model), plus `--runs`, `--epochs`, `--device` as in Task 2.

The checkpoints are small, so they are committed to GitHub: anyone on the team can regenerate every Task 4 figure without training. Models trained on Colab's GPU can be downloaded into `checkpoints/` and loaded on a CPU (`map_location="cpu"`).

## 6. Figures

1. Architecture diagram: residual block vs plain block, and the full ResNet-20 layout (`figures/task4_architecture.png`). The assignment asks for a drawing.
2. `task4_resnet_vs_plain.png`: learning curves.
3. `task4_gradient_norms.png`: first-layer gradient norm per epoch, ResNet vs plain.
4. `task4_comparison.png`: test accuracy vs number of parameters for MLP, CNN, Plain-20, and ResNet-20.

## 7. Report outline — `notebooks/task4_analysis.md`

- 4.1 What a ResNet is: degradation problem, residual learning, why 1 + F′(x) helps gradients
- 4.2 Architecture and diagram
- 4.3 Setup (same protocol as Task 2)
- 4.4 ResNet vs Plain: do the skip connections matter?
- 4.5 ResNet vs our MLP and CNN: accuracy, parameters, speed, memory
- Appendix D: full results table

## 8. Steps

1. Write the script and smoke-test it on a small subset.
2. Speed test (1 epoch) to decide laptop vs Colab.
3. Train `resnet20`, `plain20`, and `mlp`.
4. Write the report from the saved results.
5. Commit script, checkpoints, figures, and report.
