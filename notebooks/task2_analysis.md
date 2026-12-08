# Task 2 — Overfitting Analysis

**Authors:** Amanda Sousa / Mariana Montoya / Yair Ulmayev

## 2.1 Code Structure & Experimental Setup

### Code organization

- [`task2_overfitting.py`](../src/task2_overfitting.py) contains everything for this task: the larger CNN, the five training runs, the rule that detects the start of overfitting, and the plots.
- It reuses the Task 1 code rather than duplicating it. Data loading and normalization come from [`data_loader.py`](../src/data_loader.py), the baseline model is the `CIFAR10CNN` class from [`task1_cnn.py`](../src/task1_cnn.py), and the training step, evaluation, seeding, and model-size helpers come from [`task1_common.py`](../src/task1_common.py).
- Each finished run is saved as `figures/task2_run_<name>.json` (per-epoch history plus a summary). If the script is interrupted, running it again skips the runs that already finished and only redraws the figures.

### Baseline and larger CNN

The **baseline** is the CNN selected in Task 1 (`48, 96` channels, about 148k parameters). Its four convolutional layers end in global average pooling, so the classifier only sees 96 numbers per image.

The **large CNN** keeps exactly the same convolutional layers but drops the global average pooling. The final `96 × 8 × 8` feature maps are flattened into 6,144 values and passed through a 512-unit hidden layer:

```text
[same 4 conv layers as the baseline, with BatchNorm, ReLU and two MaxPool2d(2)]
→ Flatten (96 × 8 × 8 = 6,144)
→ Dropout(p) → Linear(6144, 512) → ReLU
→ Dropout(p) → Linear(512, 10)
```

The new fully connected head alone adds about 3.1 million weights, which brings the model to 3,298,682 trainable parameters, roughly 22 times more than the baseline. We chose to grow the model this way, instead of widening the convolutions, for a practical reason: fully connected layers are cheap to compute, so the large model trains at almost the same speed as the baseline on our CPU while having far more capacity to memorize. In the runs without dropout, `p = 0` and the dropout layers do nothing.

### The five runs

| Run | Model | Dropout | Weight decay (λ) |
| --- | ----- | ------: | ---------------: |
| `baseline` | Task 1 CNN | — | 0 |
| `large` | Large CNN | — | 0 |
| `large_dropout` | Large CNN | 0.5 | 0 |
| `large_weight_decay` | Large CNN | — | 0.0005 |
| `large_weight_decay_strong` | Large CNN | — | 0.005 |

We first ran weight decay only with `λ = 0.0005`. Its effect turned out to be small, so we added a second run with a ten times stronger penalty to see whether the weak result was about the method or just about the value we picked.

Note that Task 1 trained with a small fixed weight decay of `0.0001`. Here we set it to zero for the baseline and the unregularized large model, so that the only regularization in each run is the one we are testing.

### Training protocol

- The 50,000 CIFAR-10 training images are split once into **45,000 training** and **5,000 validation** images, stratified by class (`train_test_split`, `random_state=42`). All five runs use the same split.
- Every run trains for **20 epochs** with Adam, learning rate `0.0005` (the value selected in Task 1), batch size 128, and cross-entropy loss. The random seed is reset before each model is built, so the four large-CNN runs start from exactly the same initial weights and differ only in the regularization. The order of the training batches is not reset between runs, so each run sees the images in a different random order.
- After each epoch we record training and validation loss and accuracy. Whenever the validation loss reaches a new minimum, a copy of the weights is kept.
- The 10,000 test images are used only after training and never to make any choice. For each run we report two test accuracies: the model after the last epoch, and the weights from the epoch with the lowest validation loss (what early stopping would keep).

We did not use cross-validation in this task. The goal here is to watch the training dynamics of each model, not to select hyperparameters, and one fixed validation split is enough for that. It also kept the total training time to about 2.9 hours on a CPU (10,266 s for all five runs), instead of roughly five times as much.

The script was run from the repository root with its default options:

```powershell
python .\src\task2_overfitting.py
```

## 2.2 Model Capacity and Overfitting

All values below are from [`task2_summary.csv`](../figures/task2_summary.csv) and the per-run JSON histories. "Gap" is training accuracy minus validation accuracy at the last epoch.

| Model | Trainable parameters | `state_dict` size | Train acc. (epoch 20) | Val. acc. (epoch 20) | Gap | Lowest val. loss (epoch) | Val. loss at epoch 20 | Test acc., last epoch | Test acc., best-val. weights |
| ----- | -------------------: | ----------------: | --------------------: | -------------------: | --: | -----------------------: | --------------------: | --------------------: | ---------------------------: |
| Baseline CNN | 148,282 | 0.58 MiB | 85.52% | 75.88% | 9.64 pp | 0.697 (18) | 0.740 | 74.86% | 75.33% |
| Large CNN | 3,298,682 | 12.60 MiB | 98.20% | 77.96% | 20.24 pp | 0.644 (7) | 1.128 | 77.74% | 78.27% |

![Baseline vs large CNN learning curves](../figures/task2_capacity.png)

The large CNN shows overfitting very clearly. Its training loss falls almost to zero (0.051 at epoch 20), and by epoch 10 it already classifies more than 95% of the training images correctly. Validation does not follow. Validation loss reaches its lowest value at epoch 7 (0.644) and then climbs for the rest of training, ending at 1.128, about 75% above its minimum. Validation accuracy stays flat around 78–81% from epoch 6 onward. In other words, everything the model gains after epoch 7 is memorization of the training images, not knowledge that transfers to new ones. At the end, the gap between training and validation accuracy is 20 percentage points, twice the baseline's.

The baseline behaves very differently. With only 148k parameters and global average pooling, it cannot memorize the training set in 20 epochs: training accuracy is still rising slowly at 85.5%, and its best validation loss comes near the end (epoch 18). Its gap grows much more slowly, to about 10 points. Its validation curve is, however, very noisy, with sudden jumps such as 0.83 → 1.31 between epochs 6 and 11, while its training loss decreases smoothly. A plausible cause is that, in evaluation mode, BatchNorm uses running averages of the batch statistics, and in this small unregularized model those averages can shift a lot from one epoch to the next. We come back to this noise in Section 2.3 because it affects the overfitting threshold.

Two things are worth pointing out. First, more capacity did not only mean more overfitting: the large model also learned faster (validation loss 0.670 vs 1.040 at epoch 3) and ended with a higher test accuracy (77.7% vs 74.9%). Overfitting is about the *gap* between training and validation behavior, and a model can overfit badly and still be more accurate than a smaller one. Second, keeping the weights from the epoch with the lowest validation loss slightly improved test accuracy for both models (+0.5 pp), which is the basic idea behind early stopping. With 20 epochs, the baseline also improved by about 10 points over the 64.8% test accuracy of Task 1, where it was trained for only 4 epochs.

Training time was similar for both models (117 s per epoch for the baseline and 99 s for the large CNN), confirming that the extra fully connected parameters are cheap to compute. These timings were measured on a laptop that was also being used for other things, so differences of 10–15% between runs should not be read as meaningful.

## 2.3 When Does Overfitting Start? A Computational Threshold

### The rule

We define the onset of overfitting with the same rule that early stopping uses. During training we keep track of the lowest validation loss seen so far. If the validation loss fails to improve on that minimum for **3 consecutive epochs** (the *patience*), we say that overfitting has started, and we place its onset at the epoch where the minimum was reached. In code, this is the `overfitting_onset` function:

```python
for epoch, loss in enumerate(validation_losses, start=1):
    if loss < best_loss:
        best_loss, best_epoch, epochs_without_improvement = loss, epoch, 0
    else:
        epochs_without_improvement += 1
        if epochs_without_improvement == patience:
            return best_epoch
```

We use validation **loss** rather than accuracy because loss reacts earlier. Once a model starts memorizing, it becomes overconfident on the validation images it gets wrong, and the loss goes up before the accuracy clearly goes down.

### What the rule found

| Run | Onset epoch (patience 3) | Onset epoch (patience 5) | Epoch of lowest validation loss over all 20 epochs | Verdict |
| --- | -----------------------: | -----------------------: | -------------------------------------------------: | ------- |
| Baseline CNN | 6 | 6 | 18 | False alarm: validation loss recovered later |
| Large CNN | 7 | 7 | 7 | Clear overfitting from epoch 7 |
| Large CNN + Dropout | not detected | not detected | 19 | No overfitting within 20 epochs |
| Large CNN + Weight decay (λ = 0.0005) | 5 | 5 | 5 | Overfitting from epoch 5 |
| Large CNN + Weight decay (λ = 0.005) | 8 | 15 | 15 | False alarm with patience 3; patience 5 finds the true minimum |

The patience-3 onsets are also marked as dotted vertical lines in the learning-curve figures. The patience-5 column was obtained by rerunning the script with `--patience 5`, which recomputes the onset from the saved curves without retraining.

For the large CNN and the mild weight-decay run, the rule works well: the epoch it picks is the true minimum of the validation loss, and after it the validation loss never comes back down. For the dropout run, the validation loss is still improving at epoch 19, so the rule correctly reports no onset.

The baseline is the interesting failure. Its validation loss had a local minimum at epoch 6, then stayed above it for several epochs, so the rule fired. But because the curve is so noisy, the loss later dropped below that value and reached its real minimum at epoch 18. If we had used this rule to stop training, we would have stopped the baseline at epoch 6 with a validation accuracy of 71.8%, instead of reaching 76.1% later. The strong weight-decay run shows the same problem in a milder form. Its validation loss dipped at epoch 8, rose for three epochs, and then went lower again, reaching its true minimum at epoch 15. Here a patience of 5 is enough to avoid the false alarm, but for the baseline even 5 epochs is not.

This shows the main weakness of a patience-based threshold: it assumes that the validation curve is reasonably smooth. With a noisy curve, a short patience can stop too early, and a long patience wastes computation on models that really are overfitting. There is no single patience value that is right for every model. In practice, the threshold should be judged together with the trend of the generalization gap:

![Generalization gap for all runs](../figures/task2_generalization_gap.png)

The figure plots validation loss minus training loss for every epoch. A gap that keeps growing means the model is fitting the training set in ways that do not transfer. The large CNN's gap grows almost steadily to about 1.08. Mild weight decay follows a similar but lower path (about 0.71). With strong weight decay, the gap stays between roughly 0.2 and 0.45 from epoch 9 onward (0.33 at the end) instead of growing. The baseline's gap jumps up and down but does not keep growing (about 0.31 at the end), which agrees with our reading that its epoch-6 onset was a false alarm. With dropout, the gap stays below 0.2 throughout. In the first epochs the gap is negative for every run. This is a measurement effect rather than a real result: training loss is averaged over the whole epoch while the model is still improving (and, for dropout, with half of the units switched off), whereas validation loss is measured at the end of the epoch with the full network.

## 2.4 Dropout vs. Weight Decay

### How each method works

**Dropout.** During training, every unit in a dropout layer is switched off at random with probability `p`. For an activation vector `h`, the layer computes

$$\tilde{h} = \frac{m \odot h}{1-p}, \qquad m_i \sim \text{Bernoulli}(1-p),$$

where `⊙` is element-wise multiplication. Dividing by `1 − p` keeps the expected activation the same, so nothing has to change at test time: in evaluation mode dropout is simply turned off and every unit is used. Because a different random subset of units is active at every training step, the network effectively trains a huge number of thinned sub-networks that share weights, and at test time it behaves roughly like their average. No unit can rely on a specific partner being present, which discourages the co-adapted, very specific feature combinations that memorization needs. In our large CNN, dropout with `p = 0.5` is applied to the flattened features and to the 512-unit hidden layer, which is where almost all of the extra parameters live.

**Weight decay (L2 regularization).** Weight decay changes the objective itself by adding a penalty on the size of the weights:

$$\tilde{L}(w) = L(w) + \frac{\lambda}{2}\lVert w\rVert^2, \qquad \nabla \tilde{L}(w) = \nabla L(w) + \lambda w.$$

With plain gradient descent and learning rate `η`, one update becomes

$$w \leftarrow w - \eta\,\nabla L(w) - \eta\lambda w = (1-\eta\lambda)\,w - \eta\,\nabla L(w),$$

so every step first shrinks each weight slightly toward zero and then applies the usual gradient step. A weight can only stay large if the data keeps pushing it there. This favors smaller, smoother solutions, which are less able to fit noise in individual training images. We tested two strengths, `λ = 0.0005` and `λ = 0.005`, through the `weight_decay` argument of `torch.optim.Adam`. This is the *coupled* form of L2: `λw` is added to the gradient before Adam rescales each parameter's step, so the shrinkage each weight feels also depends on Adam's per-parameter step size (unlike AdamW, which decouples the two). The penalty is applied to all trainable parameters, including biases and BatchNorm parameters.

**The main differences.**

| | Dropout | Weight decay |
| --- | --- | --- |
| What it acts on | Activations (unit outputs) | Weights (parameters) |
| Nature | Stochastic: random noise at every training step | Deterministic: an extra term in the loss |
| Where | Only the layers where it is inserted (here the FC head) | Every parameter passed to the optimizer |
| Training vs. test | Model behaves differently in training and evaluation | Same model in both; only the training objective changes |
| Computational cost | One random mask per step; free at test time | One extra `λw` term per update; free at test time |
| Hyperparameter | Drop probability `p` | Penalty strength `λ` |

One more difference matters in a network with BatchNorm. A convolution followed by BatchNorm gives the same output if its weights are multiplied by any constant, because BatchNorm re-normalizes them. For those layers, L2 does not really limit what the network can represent; it mostly changes the effective learning rate. Weight decay acts as a true capacity limit mainly on the fully connected head, which is also where dropout acts and where most of the large model's parameters are.

### Empirical results

| Large CNN run | Train acc. (epoch 20) | Val. acc. (epoch 20) | Gap | Lowest val. loss (epoch) | Val. loss at epoch 20 | Onset | Test acc., last epoch | Test acc., best-val. weights |
| ------------- | --------------------: | -------------------: | --: | -----------------------: | --------------------: | ----: | --------------------: | ---------------------------: |
| No regularization | 98.20% | 77.96% | 20.24 pp | 0.644 (7) | 1.128 | 7 | 77.74% | 78.27% |
| Dropout, p = 0.5 | 86.33% | 81.42% | **4.91 pp** | **0.524 (19)** | **0.546** | none | **81.52%** | **81.53%** |
| Weight decay, λ = 0.0005 | 97.48% | 80.32% | 17.16 pp | 0.598 (5) | 0.788 | 5 | 79.74% | 78.81% |
| Weight decay, λ = 0.005 | 91.09% | 80.94% | 10.15 pp | 0.577 (15) | 0.593 | 8 | 80.51% | 80.09% |

![Dropout vs weight decay on the large CNN](../figures/task2_regularization.png)

**Dropout** had a strong effect. The training curves change the most: training accuracy rises much more slowly and ends at 86% instead of 98%, because during training the network never gets to use all of its units at once and cannot rely on the specific unit combinations that memorization needs. In exchange, the validation curve keeps improving for the entire run. The validation loss reaches its lowest value at epoch 19 (0.524), lower than any other run ever reached, and the final accuracy gap shrinks from 20 points to under 5. On the test set, dropout gave the best result of all five runs, 81.5%, about 3.8 points above the unregularized large model. Adding dropout did not make training noticeably slower (112 s per epoch).

**Mild weight decay (λ = 0.0005)** helped, but much less. Its training curves are almost identical to those of the unregularized model: it still reaches 97.5% training accuracy, so it could still nearly memorize the training set. What changed is mostly the validation side. The validation loss rises more slowly after its minimum (0.788 at epoch 20 instead of 1.128), and the gap ends 3 points smaller. Final test accuracy improved by about 2 points (79.7% vs 77.7%). The onset came earlier (epoch 5 vs 7), but at a lower minimum (0.598 vs 0.644), so this weight decay did not delay overfitting so much as reduce how much it hurts.

**Strong weight decay (λ = 0.005)** made a much clearer difference, and this time it is visible on the training side too. Training accuracy climbs more slowly and ends at 91% instead of 97–98%, and the training loss stays at 0.264 instead of dropping to about 0.07. In other words, the penalty now actually stops the network from fitting the training set perfectly, which is what we expect from the update rule: the larger λ is, the harder every weight is pulled back toward zero at each step. On the validation side, the loss kept improving until epoch 15 (0.577) and ended at 0.593, much lower than with the mild penalty (0.788) or with none (1.128). The accuracy gap halved compared with the mild penalty (10.2 vs 17.2 points), and test accuracy rose to 80.5%, 2.8 points above the unregularized model. Its validation curve is noticeably noisier than the dropout one, though, jumping from 0.596 to 0.756 and back to 0.577 within three epochs.

There is one more surprising detail in both weight-decay runs. The weights from the lowest-validation-loss epoch scored slightly *lower* on the test set than the weights from the last epoch (78.8% vs 79.7% with the mild penalty, 80.1% vs 80.5% with the strong one). Loss and accuracy measure different things. A model that becomes more confident can make a few very confident mistakes that raise the loss, while still getting more images right overall. Choosing the "best" epoch by loss or by accuracy can therefore give different answers.

**Why did dropout work better here?** We think there are two reasons, both connected to where each method acts. First, about 95% of the large model's parameters are in the new fully connected head, and that is exactly where we placed dropout, so it attacks the part of the network that is doing the memorizing. Weight decay spreads its effect over all parameters, including the convolutions, and as explained above, for convolutions followed by BatchNorm the L2 penalty barely limits what the layer can represent. Second, with Adam's coupled weight decay, the `λw` term is rescaled by Adam's adaptive step sizes, which weakens the shrinkage for parameters with large gradients, so a larger λ is needed to get the same effect. Our two weight-decay runs support this: going from `λ = 0.0005` to `λ = 0.005` moved every number toward the dropout result (gap 17.2 → 10.2 points, test accuracy 79.7% → 80.5%), but even the stronger penalty did not reach it (4.9 points, 81.5%). An even larger λ, or AdamW, might close the remaining difference, but we did not test that.

Putting the five runs side by side, the ordering is the same whether we look at the final gap, the final validation loss, or the test accuracy: no regularization < mild weight decay < strong weight decay < dropout.

**Limitations.** Each configuration was trained once, with one seed, a single value of `p`, and only two values of `λ`. With 10,000 test images, a test accuracy around 80% has a 95% confidence interval of roughly ±0.8 points. The improvements of dropout (+3.8 points) and strong weight decay (+2.8 points) over the unregularized model are therefore larger than this sampling error. The 1-point difference between dropout and strong weight decay, and the 0.8-point difference between the two weight-decay runs, are not, so on test accuracy alone those pairs should be considered close. Dropout's advantage is clearer in the training dynamics: compared with strong weight decay, it has the smaller loss gap at every one of the 20 epochs and the lower validation loss at 16 of them. We did not repeat the training with different seeds, so the run-to-run variability of training itself is not measured.

## Appendix B: Task 2 Results

Each row summarizes one 20-epoch run. All runs used the same 45,000 / 5,000 train/validation split, Adam with learning rate `0.0005`, and batch size 128.

| Run | Parameters | Dropout | Weight decay | Onset epoch | Lowest val. loss | Final val. loss | Best val. acc. | Final train acc. | Final val. acc. | Gap | Test acc., last epoch | Test acc., best-val. weights | Time/epoch |
| --- | ---------: | ------: | -----------: | ----------: | ---------------: | --------------: | -------------: | ---------------: | --------------: | --: | --------------------: | ---------------------------: | ---------: |
| `baseline` | 148,282 | 0 | 0 | 6 | 0.6965 | 0.7401 | 76.08% | 85.52% | 75.88% | 9.64 pp | 74.86% | 75.33% | 117.3 s |
| `large` | 3,298,682 | 0 | 0 | 7 | 0.6436 | 1.1276 | 81.36% | 98.20% | 77.96% | 20.24 pp | 77.74% | 78.27% | 99.2 s |
| `large_dropout` | 3,298,682 | 0.5 | 0 | — | 0.5242 | 0.5463 | 82.46% | 86.33% | 81.42% | 4.91 pp | 81.52% | 81.53% | 112.0 s |
| `large_weight_decay` | 3,298,682 | 0 | 0.0005 | 5 | 0.5980 | 0.7884 | 81.12% | 97.48% | 80.32% | 17.16 pp | 79.74% | 78.81% | 101.2 s |
| `large_weight_decay_strong` | 3,298,682 | 0 | 0.005 | 8 | 0.5766 | 0.5929 | 80.94% | 91.09% | 80.94% | 10.15 pp | 80.51% | 80.09% | 83.6 s |

The strong weight-decay run was trained later, when the laptop was not being used for anything else, which likely explains its shorter time per epoch.

Validation loss at every epoch, to show the noise discussed in Section 2.3 (bold = lowest value of each run):

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 |
| --- | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: |
| `baseline` | 1.309 | 1.248 | 1.040 | 1.345 | 1.022 | 0.827 | 0.842 | 0.860 | 0.889 | 0.938 | 1.305 | 0.964 | 1.269 | 1.038 | 0.794 | 1.028 | 0.924 | **0.697** | 0.719 | 0.740 |
| `large` | 0.965 | 0.801 | 0.670 | 0.699 | 0.667 | 0.648 | **0.644** | 0.647 | 0.734 | 0.753 | 0.693 | 0.813 | 0.874 | 0.949 | 0.815 | 0.919 | 0.958 | 0.921 | 0.894 | 1.128 |
| `large_dropout` | 1.009 | 0.888 | 0.794 | 0.736 | 0.663 | 0.711 | 0.604 | 0.612 | 0.609 | 0.587 | 0.573 | 0.567 | 0.586 | 0.549 | 0.658 | 0.530 | 0.535 | 0.529 | **0.524** | 0.546 |
| `large_weight_decay` | 0.891 | 0.741 | 0.749 | 0.744 | **0.598** | 0.608 | 0.658 | 0.610 | 0.615 | 0.723 | 0.806 | 0.680 | 0.745 | 0.778 | 0.682 | 0.789 | 0.843 | 0.771 | 0.797 | 0.788 |
| `large_weight_decay_strong` | 1.065 | 0.744 | 0.882 | 0.709 | 0.690 | 0.685 | 0.648 | 0.630 | 0.662 | 0.784 | 0.722 | 0.596 | 0.756 | 0.747 | **0.577** | 0.601 | 0.665 | 0.724 | 0.641 | 0.593 |

Full logged results: [summary CSV](../figures/task2_summary.csv) and the per-run histories in `figures/task2_run_<name>.json`.
