# Task 3 — Data Augmentation on CIFAR-10

**Authors:** Amanda Sousa / Mariana Montoya / Yair Ulmayev

## 3.1 Code Structure, Augmentation Pipeline & Experimental Setup

### Code organization

* [`task3_cnn.py`](../src/task3_cnn.py) implements the visual demonstration of individual geometric transformations, constructs both unaugmented and augmented CIFAR-10 data loaders, defines the convolutional architecture, and runs the comparative training and evaluation routines.
* All experiments normalize RGB channels with means `(0.4914, 0.4822, 0.4465)` (the CIFAR-10 training-set channel means) and standard deviations `(0.2023, 0.1994, 0.2010)`, a commonly used set of constants. These standard deviations are smaller than the values computed over all training pixels of each channel, `(0.2470, 0.2435, 0.2616)`, which are used in Tasks 1, 2, and 4. This only rescales the inputs slightly and is applied identically to both runs, so it does not affect the comparison in this task.
* Output figures are automatically exported to [`task3_figures/`](../src/task3_figures/) at 300 DPI, including the sample transformation grid (`augmentation_examples.png`), training curves (`training_comparison.png`), confusion matrices (`confusion_matrices.png`), and per-class accuracy comparison (`per_class_accuracy.png`).

### Augmentation transformations

To evaluate the effect of geometric data augmentation on generalization, five spatial transformations were implemented using `torchvision.transforms` and demonstrated on a sample image (`horse`):

1. **Random Crop:** `RandomCrop(32, padding=4)` pads the `32 × 32` image with 4 pixels on all borders and extracts a random `32 × 32` patch, introducing translation invariance.
2. **Rotation:** `RandomRotation(degrees=15)` (shown in the figure at a fixed `25°` for clarity) rotates the image around its center to simulate orientation variance.
3. **Zoom / Resize:** `RandomResizedCrop(32, scale=(0.8, 1.0))` (visualized at `scale=(0.6, 0.75)`) crops a sub-region and resizes it back to `32 × 32`, simulating scale changes.
4. **Horizontal Flip:** `RandomHorizontalFlip(p=0.5)` mirrors the image along the vertical axis, preserving semantic class identity for natural objects.
5. **Vertical Flip:** `RandomVerticalFlip(p=0.1)` inverts the image upside-down; applied with low probability (`p=0.1`) during training because upside-down orientations are rare in natural test images.

![Data augmentation transformations on a CIFAR-10 sample](../src/task3_figures/augmentation_examples.png)

### CNN architecture and training protocol

Both the baseline (unaugmented) and augmented runs use the exact same 4-convolutional-layer CNN architecture (total depth 6 including two fully connected layers, totaling **2,341,514** trainable parameters) to isolate the effect of the input distribution:

```text
Conv2d(3, 32, 3×3, pad=1) → BatchNorm2d → ReLU
→ Conv2d(32, 64, 3×3, pad=1) → BatchNorm2d → ReLU → MaxPool2d(2)
→ Conv2d(64, 128, 3×3, pad=1) → BatchNorm2d → ReLU
→ Conv2d(128, 128, 3×3, pad=1) → BatchNorm2d → ReLU → MaxPool2d(2)
→ Flatten → Linear(8192, 256) → ReLU → Dropout(0.3) → Linear(256, 10)
```

Both models were initialized identically (`seed=42`) and trained on the 50,000-image CIFAR-10 training split for **20 epochs** with batch size `128`, cross-entropy loss, the Adam optimizer (`lr=0.001`), and a `CosineAnnealingLR` schedule (`T_max=20`). The 10,000-image test set remained strictly unaugmented and was evaluated after each epoch only to draw the learning curves; it was not used to choose any setting or epoch, and the accuracies we report are from the final epoch (which was also the best test epoch for both runs). The recorded run conditions were CPU, with virtually identical compute times across both regimes (~1.8% runtime overhead for on-the-fly CPU augmentations).

## 3.2 Performance Comparison: With vs. Without Augmentation

The table below summarizes the training and test metrics for the baseline CNN and the augmentation-trained CNN across the 20-epoch training run.

| Training Regime                 | Final Train Accuracy | Final Test Accuracy | Best Test Accuracy (Epoch) | Train–Test Gap (Final) | Final Train Loss | Final Test Loss | Total Fit Time; Avg/Epoch | Net Test Accuracy Change |
|---------------------------------|---------------------:|--------------------:|---------------------------:|-----------------------:|-----------------:|----------------:|--------------------------:|-------------------------:|
| Without Augmentation (Baseline) |               95.85% |              84.06% |            84.06% (Ep. 20) |              +11.79 pp |           0.1217 |          0.5717 | 1,427.23 s; 71.36 s/epoch |                        — |
| With Data Augmentation          |               70.31% |              76.41% |            76.41% (Ep. 20) |               -6.10 pp |           0.8478 |          0.6863 | 1,452.31 s; 72.62 s/epoch |             **-7.65 pp** |

![Training and test learning curves with vs. without augmentation](../src/task3_figures/training_comparison.png)

### Learning dynamics and why heavy augmentation lowered 20-epoch test accuracy

* **Overfitting vs. underfitting trade-off:** Without augmentation, the 2.34M-parameter CNN rapidly memorized the static 50,000 training images, reaching **95.85%** training accuracy while test accuracy plateaued at **84.06%** (a generalization gap of **+11.79 pp**). In contrast, stacking five stochastic augmentations prevented memorization completely: final training accuracy reached only **70.31%**—lower than the clean test accuracy of **76.41%** (a negative gap of **-6.10 pp**), indicating strong regularization and incomplete convergence within 20 epochs.
* **Information loss on low-resolution (`32 × 32`) images:** Composing `RandomCrop(32, padding=4)`, `RandomRotation(15°)`, and `RandomResizedCrop(scale=(0.8, 1.0))` simultaneously on `32 × 32` images frequently crops out peripheral object features (such as ears, tails, or wings) and introduces bilinear interpolation blur, leaving background textures (grass, foliage, sky) as dominant cues.
* **Domain shift from vertical flips:** Including `RandomVerticalFlip(p=0.1)` exposes the network to upside-down animals and vehicles that never appear in the upright CIFAR-10 test set, forcing the model to allocate capacity to out-of-distribution orientations.
* **Insufficient training horizon:** Because augmented training presents a constantly shifting target, 20 epochs was insufficient for the augmented model to finish converging (its test accuracy was still climbing monotonically at Epoch 20, whereas the unaugmented model had largely plateaued by Epoch 15).

## 3.3 Class-Level Error & Confusion Matrix Analysis

To examine how data augmentation altered decision boundaries across individual object categories, normalized confusion matrices and per-class test accuracies were computed on the 10,000-image test set.

![Normalized confusion matrices without and with augmentation](../src/task3_figures/confusion_matrices.png)

![Per-class test accuracy comparison](../src/task3_figures/per_class_accuracy.png)

### Key class-level observations

* **Classes that improved with augmentation:** Only two categories gained accuracy under the heavy augmentation pipeline: **`frog`** (**+4.7 pp**, rising from `88.1%` to `92.8%`) and **`automobile`** (**+1.1 pp**, from `92.4%` to `93.5%`). Rigid vehicles (`automobile`, `truck`) proved highly resilient to geometric distortion, while `frog` benefited from increased recall at the expense of over-predicting the class.
* **Severely degraded classes:** Fine-grained mammal and bird categories suffered substantial drops—most notably **`cat`** (**-28.7 pp**, falling from `71.1%` to `42.4%`), **`dog`** (**-16.8 pp**, from `76.1%` to `59.3%`), **`bird`** (**-12.5 pp**, from `75.8%` to `63.3%`), and **`deer`** (**-12.3 pp**, from `82.7%` to `70.4%`). These classes rely heavily on subtle local contours and upright anatomical structure, which are disrupted by combined cropping, zooming, and vertical flipping.
* **Dominant confusion shift toward `frog`:** Inspecting the top off-diagonal errors in the augmented model reveals a systematic bias toward predicting `frog` when animal features are cropped or blurred against green/earthy backgrounds:
  1. True **`cat`** misclassified as **`frog`**: **18.9%** (up from **3.8%** without augmentation).
  2. True **`bird`** misclassified as **`frog`**: **13.8%** (up from **4.2%** without augmentation).
  3. True **`deer`** misclassified as **`frog`**: **13.5%** (up from **2.0%** without augmentation).

## Appendix C: Task 3 Per-Class Test Accuracy Breakdown

Values represent class-wise recall (diagonal entries of the normalized confusion matrices) evaluated on the 1,000 test images per class.

| Class            | Without Augmentation (%) | With Augmentation (%) | Difference (pp) |
|------------------|-------------------------:|----------------------:|----------------:|
| `airplane`       |                    86.4% |                 84.4% |            -2.0 |
| `automobile`     |                    92.4% |                 93.5% |            +1.1 |
| `bird`           |                    75.8% |                 63.3% |           -12.5 |
| `cat`            |                    71.1% |                 42.4% |           -28.7 |
| `deer`           |                    82.7% |                 70.4% |           -12.3 |
| `dog`            |                    76.1% |                 59.3% |           -16.8 |
| `frog`           |                    88.1% |                 92.8% |            +4.7 |
| `horse`          |                    87.6% |                 82.2% |            -5.4 |
| `ship`           |                    90.6% |                 86.5% |            -4.1 |
| `truck`          |                    89.8% |                 89.3% |            -0.5 |
| **Overall Mean** |               **84.06%** |            **76.41%** |       **-7.65** |