# HW3 — CNN and MLP on CIFAR-10

This repository contains the code and figures for the four assignment tasks. Task 1 compares an MLP and a CNN using stratified cross-validation for model selection and a final evaluation on the held-out CIFAR-10 test set.

## Set up the environment

Use Python 3.10 or newer. From the repository root, create and activate a virtual environment, then install the pinned dependencies:

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, replace the activation command with `source venv/bin/activate`.

## Run Task 1

Run both scripts from the repository root:

```powershell
python src/task1_mlp.py
python src/task1_cnn.py
```

Each script downloads CIFAR-10 into the ignored `data/` directory if needed. By default, each searches two configurations with 5-fold stratified cross-validation and 5 epochs per fold, then fits the selected configuration on the full training split and evaluates once on the test split. Training takes a while; to shorten a trial, pass options such as `--folds 2 --epochs 1`.

Results and figures are written to `figures/`: cross-validation tables, a final test summary, learned weights, and learning curves. The summary reports parameter count, estimated FP32 parameter memory, serialized state-dictionary size, and training time. Keep the test split out of model selection and use only the final test metrics in the report.

The introductory exploration notebook is `notebooks/task1_exploration.ipynb`.
