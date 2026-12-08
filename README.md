# HW3 — CNN and MLP on CIFAR-10

**Authors:** Amanda Sousa / Mariana Montoya / Yair Ulmayev

This repository contains the code, figures, and report for the four assignment tasks on CIFAR-10:

1. **Comparison between CNN and MLP**: hyperparameter search with stratified 5-fold cross-validation, comparison of accuracy, parameters, training speed, and memory, and visualization of the learned weights.
2. **Overfitting analysis**: a larger CNN, learning curves, an overfitting threshold, and Dropout vs. weight decay.
3. **Data augmentation**: random crop, rotation, zoom, and flips, retraining the CNN with and without augmentation, and confusion matrices.
4. **Creativity task**: understanding residual networks (ResNet-20 vs. the same network without skip connections), compared with the MLP and CNN from Task 1.

**The full report is [`HW3_report.pdf`](HW3_report.pdf).** It combines the four write-ups in `notebooks/` into one document, with appendices A–D at the end.

## Repository structure

```text
HW3_report.pdf              final report (all four tasks)
notebooks/
  task1_analysis.md ... task4_analysis.md   write-up of each task
  task1_exploration.ipynb   introductory exploration of the data
  task4_plan.md             plan for Task 4
src/
  data_loader.py            CIFAR-10 download and normalization (Tasks 1, 2, 4)
  task1_common.py           shared training, cross-validation, and plotting helpers
  task1_mlp.py, task1_cnn.py
  task2_overfitting.py
  task3_cnn.py              figures go to src/task3_figures/
  task4_resnet.py, task4_diagram.py
figures/                    figures and results of Tasks 1, 2, and 4
checkpoints/                trained Task 4 models (so Task 4 does not need retraining)
```

## Set up the environment

Use Python 3.10–3.13 (the pinned `numpy==2.2.6` has no ready-made package for Python 3.14). From the repository root, create and activate a virtual environment, then install the pinned dependencies:

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, replace the activation command with `source venv/bin/activate`.

All scripts are run from the repository root. Each one downloads CIFAR-10 into the ignored `data/` directory if needed. The training times below were measured on a laptop CPU; a GPU is much faster and is used automatically when available.

## Task 1 — CNN vs. MLP

```powershell
python src/task1_mlp.py
python src/task1_cnn.py
```

Each script searches two configurations with 5-fold stratified cross-validation and 5 epochs per fold, then fits the selected configuration on the full training split and evaluates once on the test split. This takes about 11 minutes for the MLP and about 2 hours for the CNN; to shorten a trial, pass options such as `--folds 2 --epochs 1`.

Results are written to `figures/`: cross-validation tables, a final test summary, learned first-layer weights, and learning curves. The summary reports parameter count, estimated FP32 parameter memory, serialized state-dictionary size, and training time.

## Task 2 — Overfitting

```powershell
python src/task2_overfitting.py
```

Trains five models for 20 epochs on a fixed 45,000 / 5,000 train/validation split: the Task 1 CNN, a larger CNN, and the larger CNN with Dropout, mild weight decay, and strong weight decay. Each finished run is saved as `figures/task2_run_<name>.json`, and runs that are already saved are skipped. Because all five runs are in the repository, the command above only redraws the figures and the summary in a few seconds. Training everything from scratch takes about 3 hours (`--force`).

Useful options: `--runs large large_dropout` (only some runs), `--patience 5` (recompute the overfitting onset with a different patience, without retraining).

## Task 3 — Data augmentation

```powershell
python src/task3_cnn.py
```

Draws the transformation examples, then trains the same CNN for 20 epochs without and with augmentation and evaluates both on the test set. This takes about 50 minutes. The figures (transformation examples, learning curves, confusion matrices, and per-class accuracy) are written to `src/task3_figures/`, and the summary metrics are printed to the console.

## Task 4 — ResNet

```powershell
python src/task4_resnet.py
python src/task4_diagram.py
```

Trains ResNet-20, the same network without skip connections (Plain-20), and the Task 1 MLP with the Task 2 protocol; the Task 1 CNN results are reused from Task 2. The trained weights are in `checkpoints/`, so the first command loads them instead of training and regenerates every Task 4 number and figure in about 30 seconds. If training is interrupted, the script resumes from the last completed epoch.

Useful options: `--plots-only` (never train), `--force --runs resnet20` (retrain one model on purpose), `--runs resnet56 plain56` (the deeper pair, not used in the report).

## Notes

- The test split is never used for model selection: Tasks 1, 2, and 4 use cross-validation or a validation split, and the test set only for the final evaluation.
- The write-ups in `notebooks/` link to the exact figures and result files used in the report.
