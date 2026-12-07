# Task 1 — CNN and MLP on CIFAR-10

**Authors:** Amanda Sousa / Mariana Montoya / Yair Ulmayev

## 1.1 Code Structure & Architectural Compliance

### Code organization

- [`data_loader.py`](../src/data_loader.py) downloads CIFAR-10 when needed, converts images to tensors, and normalizes each RGB channel using the fixed CIFAR-10 training-set means `(0.4914, 0.4822, 0.4465)` and standard deviations `(0.2470, 0.2435, 0.2616)`.
- [`task1_common.py`](../src/task1_common.py) provides shared seeding, device selection, data loaders, training and evaluation loops, stratified cross-validation, timing, CSV output, and plotting. Models are trained with Adam, cross-entropy loss, and a fixed weight decay of `0.0001`.
- [`task1_mlp.py`](../src/task1_mlp.py) defines the MLP and its two candidate hidden-layer configurations.
- [`task1_cnn.py`](../src/task1_cnn.py) defines the CNN and its two candidate channel configurations. Both scripts expose the same command-line defaults and use the shared workflow.

### MLP architecture

Each CIFAR-10 image has shape `3 × 32 × 32` and is flattened to a 3,072-dimensional vector. The selected MLP is:

```text
Flatten
→ Linear(3072, 512) → ReLU → Dropout(0.2)
→ Linear(512, 256) → ReLU
→ Linear(256, 10)
```

It therefore has two hidden layers, as required. Dropout is applied after the first hidden layer during training.

### CNN architecture

The selected CNN uses four `3 × 3` convolutional layers, each followed by BatchNorm and ReLU. Max pooling follows each pair of convolutions. Adaptive average pooling produces one value per final channel before classification:

```text
Conv2d(3, 48, 3×3) → BatchNorm → ReLU
→ Conv2d(48, 48, 3×3) → BatchNorm → ReLU → MaxPool2d(2)
→ Conv2d(48, 96, 3×3) → BatchNorm → ReLU
→ Conv2d(96, 96, 3×3) → BatchNorm → ReLU → MaxPool2d(2)
→ AdaptiveAvgPool2d(1×1) → Flatten → Linear(96, 10)
```

Counting trainable convolutional and fully connected layers, the network has four convolutional layers plus one fully connected output layer (depth 5). It thus exceeds the minimum depth of four and uses kernels of at least `3 × 3`.

### Evaluation protocol

Both scripts use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the same 50,000-image training split. For every candidate configuration, the validation accuracy is recorded at each epoch; the best epoch in each fold is selected. The winning configuration is the one with the highest mean of these five fold-wise best accuracies. The final-fit epoch count is the rounded mean best epoch of the winning configuration: 5 for the MLP and 4 for the CNN.

Each selected model is then reinitialized and trained on all 50,000 training images for its selected epoch count. The 10,000-image test set is evaluated only after selection and final training. The completed runs used the scripts' defaults from the repository root:

```powershell
python .\src\task1_mlp.py
python .\src\task1_cnn.py
```

The recorded run conditions were CPU, batch size 128, maximum 5 epochs per fold, and seed 42. The scripts choose a device automatically; the logs report CPU.

## 1.2 Performance & Resource Comparison (CNN vs. MLP)

The following results are from the generated summary and cross-validation CSVs. Cross-validation values are the mean and sample standard deviation of each fold's **best** validation accuracy. Final-fit time is measured by `final_training_seconds`; average time per epoch is calculated by dividing this value by the final-fit epoch count.

| Model | 5-fold CV accuracy, mean ± SD | Test accuracy | Trainable parameters | FP32 parameter storage[^fp32] | Serialized `state_dict`[^state-dict] | Final fit: total; average/epoch |
| ----- | ----------------------------: | ------------: | -------------------: | ---------------------: | -----------------------: | ------------------------------: |
| MLP   |              51.69% ± 0.77 pp |        52.89% |            1,707,274 | 6,829,096 bytes (6.51 MiB) | 6,831,893 bytes (6.52 MiB) | 72.53 s; 14.51 s/epoch (5 epochs) |
| CNN   |              62.60% ± 2.11 pp |        64.77% |              148,282 | 593,128 bytes (0.57 MiB) | 604,809 bytes (0.58 MiB) | 641.02 s; 160.26 s/epoch (4 epochs) |

[^fp32]: Estimated static storage for the trainable parameters at 32 bits (4 bytes) per parameter.
[^state-dict]: Size of the PyTorch-serialized state dictionary, including model parameters, persistent buffers, and serialization overhead.

The CNN exceeded the MLP by 10.91 percentage points in mean cross-validation accuracy and 11.88 points in test accuracy, while using about 11.5 times fewer trainable parameters. Its average final-fit epoch took about 11.1 times longer on the CPU. These timings describe this run and hardware, not an architecture-independent speed ranking.

The CSVs show the average time for one fold for each configuration. Each model tested two configurations with five folds each. This gives an estimated cross-validation time of **10.25 minutes for the MLP** and **110.64 minutes for the CNN**. Adding the final training gives an estimated total of **11.46 minutes for the MLP** and **121.32 minutes for the CNN**. These are estimates from the recorded training times; they do not include startup or other overhead.

### Hyperparameter sensitivity and trade-offs

The differences below are calculated from the mean cross-validation accuracies in the full fold-by-fold search table in **Appendix A**. For the MLP, the wider configuration (`512, 256`) with a learning rate of `0.0005` improved the mean by 1.65 percentage points over `(256, 128)` with a learning rate of `0.001`. For the CNN, `(48, 96)` with learning rate `0.0005` improved the mean by only 0.16 points over `(32, 64)` with learning rate `0.001`; this difference is small relative to the fold-to-fold standard deviations. Width/channels and learning rate changed together, so this small search cannot isolate the effect of any single hyperparameter. Weight decay stayed fixed at `0.0001`; it was not tuned.

The MLP's first dense layer connects every input pixel to every hidden unit. At the selected width, this layer alone contains `3,072 × 512` weights, accounting for most of the MLP's 1.71 million trainable parameters. The CNN reuses each small convolutional filter across spatial positions and learns local receptive fields, which greatly reduces its parameter count. Convolutions nevertheless perform operations across many image locations and feature maps; in this CPU run, the CNN took substantially longer per epoch.

`parameter_bytes_float32` is the estimated storage for trainable parameters at four bytes each. `state_dict_bytes` is the serialized state-dictionary size and also includes persistent buffers and serialization overhead. Neither quantity is the total memory used while training. Peak activation memory, gradients, and optimizer state were **not measured**; dynamic memory depends on batch size, intermediate feature-map shapes, and the backend. No empirical peak-memory comparison can therefore be reported.

The learning-curve figures below show the selected configuration's best cross-validation fold, not an average across folds:

![MLP best-fold learning curves](../figures/task1_mlp_learning_curves.png)

![CNN best-fold learning curves](../figures/task1_cnn_learning_curves.png)

## 1.3 Weight Visualization, Interpretability & Task Suitability

The plots show the trained first-layer weights from the final selected models. For the MLP, each hidden unit has one weight for every input pixel; the figure reshapes 64 of its 512 first-layer weight vectors into `32 × 32 × 3` templates. These templates cover the full image and appear as diffuse, fine-grained color patterns, rather than spatially localized filters.

The CNN figure shows all 48 filters from its first convolutional layer. Each filter operates locally on a `3 × 3` patch across the three input channels. The displayed filters are small colored patterns; at this scale they are not recognizable as complete objects, but they represent local feature detectors that are reused across image locations.

![MLP first-layer weight templates](../figures/task1_mlp_first_layer_weights.png)

![CNN first convolutional filters](../figures/task1_cnn_first_layer_weights.png)

For visualization, each filter/template is independently rescaled to the `[0, 1]` display range. This makes patterns visible but removes the original weight sign and between-filter magnitude comparisons, so the figures support a qualitative comparison rather than a full explanation of model decisions. The MLP plot also shows only the first 64 of 512 hidden units.

- **CNNs:** Best suited to data with local grid topology (1D, 2D, or 3D), strong spatial or temporal neighborhood correlations, and tasks that benefit from translation invariance. Examples include natural images, 1D EEG time series or spectrograms, and 3D volumetric fMRI scans. The 2D CIFAR-10 CNN would need its dimensionality and input representation adapted for EEG or volumetric fMRI.
- **MLPs:** Best suited to tabular data and non-spatial feature vectors, such as clinical or demographic variables, summary firing rates, or pre-extracted embeddings whose feature order has no spatial meaning. They are also useful as final classifier heads on top of feature extractors.

## Appendix A: Task 1 Hyperparameter Search Results

Each row summarizes one candidate from the logged cross-validation CSVs. Fold accuracies are the best validation accuracies within each fold; mean and standard deviation are reported in percent and percentage points (pp), respectively. The winner for each architecture was selected by the highest mean fold accuracy.

| Model | Hidden sizes / channels | Learning rate | Fixed weight decay | Best validation accuracy by fold       |        Mean ± SD | Mean best epoch | Mean fit time/fold | Selection    |
| ----- | ----------------------- | ------------: | -----------------: | -------------------------------------- | ---------------: | --------------: | -----------------: | ------------ |
| MLP   | `(256, 128)`            |         0.001 |             0.0001 | 50.14%, 50.70%, 50.17%, 49.73%, 49.46% | 50.04% ± 0.47 pp |             5.0 |            56.42 s | —            |
| MLP   | `(512, 256)`            |        0.0005 |             0.0001 | 52.42%, 51.73%, 52.47%, 50.81%, 51.02% | 51.69% ± 0.77 pp |             5.0 |            66.57 s | **Selected** |
| CNN   | `(32, 64)`              |         0.001 |             0.0001 | 62.95%, 59.25%, 60.27%, 65.58%, 64.15% | 62.44% ± 2.64 pp |             4.0 |           513.44 s | —            |
| CNN   | `(48, 96)`              |        0.0005 |             0.0001 | 64.50%, 60.04%, 64.38%, 63.43%, 60.64% | 62.60% ± 2.11 pp |             3.6 |           814.19 s | **Selected** |

Full logged results: [MLP CV CSV](../figures/task1_mlp_cv_results.csv), [CNN CV CSV](../figures/task1_cnn_cv_results.csv), [MLP test summary](../figures/task1_mlp_summary.csv), and [CNN test summary](../figures/task1_cnn_summary.csv).

