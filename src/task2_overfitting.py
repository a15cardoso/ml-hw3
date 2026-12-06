"""Task 2: overfitting analysis on CIFAR-10.

Five runs, all trained with the same data split, optimizer, and learning rate:

  baseline                   Task 1 CNN (48, 96 channels, global average pooling), no regularization
  large                      Larger CNN (same convolutions + big fully connected head), no regularization
  large_dropout              Larger CNN with Dropout in the fully connected head
  large_weight_decay         Larger CNN with mild L2 weight decay (λ = 0.0005)
  large_weight_decay_strong  Larger CNN with 10x stronger L2 weight decay (λ = 0.005)

The overfitting onset is defined computationally (early-stopping rule): the epoch with the
lowest validation loss, confirmed once validation loss fails to improve on it for
`patience` consecutive epochs.

Each finished run is saved to figures/task2_run_<name>.json; rerunning the script skips
finished runs (use --force to retrain) and redraws the figures.
"""

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator
from sklearn.model_selection import train_test_split
from torch import nn

from data_loader import load_cifar10
from task1_cnn import CIFAR10CNN
from task1_common import (
    _loader,
    _run_epoch,
    choose_device,
    evaluate,
    model_size_bytes,
    seed_everything,
)


class LargeCNN(nn.Module):
    """Task 1 convolutions, but the 8x8 feature maps are flattened into a large FC head.

    Replacing global average pooling with Flatten -> Linear(6144, 512) adds ~3.1M
    parameters while adding little computation, so the model has far more capacity
    to memorize the training set.
    """

    def __init__(
        self, channels: tuple[int, int] = (48, 96), hidden: int = 512, dropout: float = 0.0
    ) -> None:
        super().__init__()
        first, second = channels
        self.features = nn.Sequential(
            nn.Conv2d(3, first, kernel_size=3, padding=1),
            nn.BatchNorm2d(first),
            nn.ReLU(),
            nn.Conv2d(first, first, kernel_size=3, padding=1),
            nn.BatchNorm2d(first),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x32 -> 16x16
            nn.Conv2d(first, second, kernel_size=3, padding=1),
            nn.BatchNorm2d(second),
            nn.ReLU(),
            nn.Conv2d(second, second, kernel_size=3, padding=1),
            nn.BatchNorm2d(second),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16 -> 8x8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(second * 8 * 8, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 10),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def build_runs(args) -> list[dict]:
    return [
        {
            "name": "baseline",
            "label": "Baseline CNN (Task 1)",
            "build": lambda: CIFAR10CNN((48, 96)),
            "dropout": 0.0,
            "weight_decay": 0.0,
        },
        {
            "name": "large",
            "label": "Large CNN",
            "build": lambda: LargeCNN(dropout=0.0),
            "dropout": 0.0,
            "weight_decay": 0.0,
        },
        {
            "name": "large_dropout",
            "label": f"Large CNN + Dropout (p={args.dropout})",
            "build": lambda: LargeCNN(dropout=args.dropout),
            "dropout": args.dropout,
            "weight_decay": 0.0,
        },
        {
            "name": "large_weight_decay",
            "label": f"Large CNN + Weight decay (λ={args.weight_decay})",
            "build": lambda: LargeCNN(dropout=0.0),
            "dropout": 0.0,
            "weight_decay": args.weight_decay,
        },
        {
            "name": "large_weight_decay_strong",
            "label": f"Large CNN + Weight decay (λ={args.strong_weight_decay})",
            "build": lambda: LargeCNN(dropout=0.0),
            "dropout": 0.0,
            "weight_decay": args.strong_weight_decay,
        },
    ]


def overfitting_onset(validation_losses: list[float], patience: int) -> int | None:
    """Return the 1-based epoch where overfitting starts, or None if not confirmed.

    Walk through the epochs keeping the best validation loss so far. If validation loss
    does not improve on that best for `patience` epochs in a row, overfitting has set in,
    and its onset is the epoch of the best loss.
    """
    best_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    for epoch, loss in enumerate(validation_losses, start=1):
        if loss < best_loss:
            best_loss, best_epoch, epochs_without_improvement = loss, epoch, 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement == patience:
                return best_epoch
    return None


def train_run(run, train_loader, validation_loader, test_dataset, device, args) -> dict:
    seed_everything(args.seed)  # same initialization randomness for every run
    model = run["build"]().to(device)
    loss_fn = nn.CrossEntropyLoss()
    # Adam's weight_decay adds λ·w to every gradient, i.e. it minimizes loss + (λ/2)·||w||².
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=run["weight_decay"]
    )
    history = {key: [] for key in ("train_loss", "train_accuracy", "validation_loss", "validation_accuracy")}
    best_validation_loss = float("inf")
    best_state = None

    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = _run_epoch(model, train_loader, loss_fn, device, optimizer)
        validation_loss, validation_accuracy = _run_epoch(model, validation_loader, loss_fn, device)
        for key, value in zip(history, (train_loss, train_accuracy, validation_loss, validation_accuracy)):
            history[key].append(value)
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
        print(
            f"    epoch {epoch:02d}/{args.epochs}: "
            f"train loss {train_loss:.3f} acc {train_accuracy:.3f} | "
            f"val loss {validation_loss:.3f} acc {validation_accuracy:.3f}"
        )
    seconds = time.perf_counter() - start

    # Test accuracy of the model after the last epoch (possibly overfitted) and of the
    # weights from the epoch with the lowest validation loss (what early stopping keeps).
    _, test_accuracy_last = evaluate(model, test_dataset, args.batch_size, device)
    model.load_state_dict(best_state)
    _, test_accuracy_best = evaluate(model, test_dataset, args.batch_size, device)

    onset = overfitting_onset(history["validation_loss"], args.patience)
    summary = {
        "run": run["name"],
        "label": run["label"],
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "state_dict_mib": round(model_size_bytes(model) / 2**20, 2),
        "dropout": run["dropout"],
        "weight_decay": run["weight_decay"],
        "epochs": args.epochs,
        "overfitting_onset_epoch": onset,
        "min_validation_loss": round(min(history["validation_loss"]), 4),
        "final_validation_loss": round(history["validation_loss"][-1], 4),
        "best_validation_accuracy": round(max(history["validation_accuracy"]), 4),
        "final_train_accuracy": round(history["train_accuracy"][-1], 4),
        "final_validation_accuracy": round(history["validation_accuracy"][-1], 4),
        "final_accuracy_gap": round(history["train_accuracy"][-1] - history["validation_accuracy"][-1], 4),
        "test_accuracy_last_epoch": round(test_accuracy_last, 4),
        "test_accuracy_best_validation_epoch": round(test_accuracy_best, 4),
        "seconds_per_epoch": round(seconds / args.epochs, 1),
    }
    return {"summary": summary, "history": history}


# One fixed color per run, so a run looks the same in every figure.
RUN_COLORS = {
    "baseline": "C0",
    "large": "C1",
    "large_dropout": "C2",
    "large_weight_decay": "C3",
    "large_weight_decay_strong": "C4",
}


def plot_comparison(results: list[dict], path: Path, title: str) -> None:
    """Loss and accuracy curves: solid = train, dashed = validation, dotted line = onset."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for result in results:
        history, summary = result["history"], result["summary"]
        color = RUN_COLORS[summary["run"]]
        epochs = np.arange(1, len(history["train_loss"]) + 1)
        for axis, metric in zip(axes, ("loss", "accuracy")):
            axis.plot(epochs, history[f"train_{metric}"], color=color, linestyle="-")
            axis.plot(epochs, history[f"validation_{metric}"], color=color, linestyle="--")
            if summary["overfitting_onset_epoch"] is not None:
                axis.axvline(summary["overfitting_onset_epoch"], color=color, linestyle=":", alpha=0.8)
        axes[0].plot([], [], color=color, label=summary["label"])
    axes[0].plot([], [], color="gray", linestyle="-", label="train")
    axes[0].plot([], [], color="gray", linestyle="--", label="validation")
    axes[0].plot([], [], color="gray", linestyle=":", label="overfitting onset")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    figure.suptitle(title)
    figure.tight_layout()
    # Legend below both panels so it never covers a curve.
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=9, frameon=False)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_gap(results: list[dict], path: Path) -> None:
    """Validation loss minus training loss: a growing gap means growing overfitting."""
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for result in results:
        history, summary = result["history"], result["summary"]
        epochs = np.arange(1, len(history["train_loss"]) + 1)
        gap = np.array(history["validation_loss"]) - np.array(history["train_loss"])
        axis.plot(epochs, gap, color=RUN_COLORS[summary["run"]], label=summary["label"])
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set(
        title="Generalization gap (validation loss − training loss)",
        xlabel="Epoch",
        ylabel="Loss gap",
    )
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="figures")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--strong-weight-decay", type=float, default=0.005)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--validation-size", type=int, default=5000)
    parser.add_argument("--max-train-samples", type=int, default=None, help="subsample training data for a quick test")
    parser.add_argument("--runs", nargs="+", default=None, help="only these runs, e.g. --runs baseline large")
    parser.add_argument("--force", action="store_true", help="retrain runs that already have saved results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles and λ

    device = choose_device(args.device)
    print(f"Device: {device}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # One stratified train/validation split of the 50,000 training images. The test set is
    # only used to report accuracy after training, never to choose anything.
    train_dataset, test_dataset = load_cifar10(args.data_dir)
    labels = np.asarray(train_dataset.targets)
    train_indices, validation_indices = train_test_split(
        np.arange(len(labels)),
        test_size=args.validation_size,
        stratify=labels,
        random_state=args.seed,
    )
    if args.max_train_samples:
        train_indices = train_indices[: args.max_train_samples]
    train_loader = _loader(train_dataset, train_indices, args.batch_size, True, args.seed)
    validation_loader = _loader(train_dataset, validation_indices, args.batch_size, False, args.seed)
    print(f"Train images: {len(train_indices)}, validation images: {len(validation_indices)}")

    results = {}
    for run in build_runs(args):
        result_path = output_dir / f"task2_run_{run['name']}.json"
        selected = args.runs is None or run["name"] in args.runs
        if result_path.exists() and not (args.force and selected):
            results[run["name"]] = json.loads(result_path.read_text(encoding="utf-8"))
            print(f"Loaded saved run: {run['name']}")
            continue
        if not selected:
            continue
        print(f"Training run: {run['label']}")
        result = train_run(run, train_loader, validation_loader, test_dataset, device, args)
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        results[run["name"]] = result
        print(f"  summary: {result['summary']}")

    if not results:
        return
    # Recompute the onset from the saved curves, so --patience also applies to loaded runs.
    for result in results.values():
        result["summary"]["overfitting_onset_epoch"] = overfitting_onset(
            result["history"]["validation_loss"], args.patience
        )
    rows = [result["summary"] for result in results.values()]
    with (output_dir / "task2_summary.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    capacity = [results[name] for name in ("baseline", "large") if name in results]
    regularization = [
        results[name]
        for name in ("large", "large_dropout", "large_weight_decay", "large_weight_decay_strong")
        if name in results
    ]
    if capacity:
        plot_comparison(capacity, output_dir / "task2_capacity.png", "Effect of model capacity on overfitting")
    if regularization:
        plot_comparison(
            regularization, output_dir / "task2_regularization.png", "Dropout vs weight decay on the large CNN"
        )
    plot_gap(list(results.values()), output_dir / "task2_generalization_gap.png")
    print(f"Figures and summary written to {output_dir}")


if __name__ == "__main__":
    main()
