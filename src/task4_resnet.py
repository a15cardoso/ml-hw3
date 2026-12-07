"""Task 4: understanding residual networks (ResNet) on CIFAR-10.

Runs, all trained with the Task 2 protocol (same 45k/5k split, 20 epochs, Adam, lr 0.0005,
no weight decay, no augmentation):

  resnet20  CIFAR ResNet-20 (He et al., 2016): 3 stages x 3 residual blocks, 16/32/64 channels
  plain20   the same 20 layers with the skip connections removed
  mlp       the Task 1 MLP (512, 256), retrained with this protocol
  cnn       the Task 1 CNN: not retrained, loaded from figures/task2_run_baseline.json

Nothing has to be retrained to rerun the script. For every run:
  1. checkpoints/task4_<run>.pt exists        -> load the weights, skip training
  2. checkpoints/task4_<run>_last.pt exists   -> resume from the last finished epoch
  3. nothing exists                           -> train and save
Use --plots-only to never train, and --force --runs <name> to retrain on purpose.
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
import torch.nn.functional as F
from matplotlib.ticker import MaxNLocator
from sklearn.model_selection import train_test_split
from torch import nn

from data_loader import load_cifar10
from task1_common import _loader, _run_epoch, choose_device, model_size_bytes, seed_everything
from task1_mlp import CIFAR10MLP


# --------------------------------------------------------------------------- models


class BasicBlock(nn.Module):
    """Two 3x3 convolutions. With residual=True the input is added back before the last ReLU."""

    def __init__(self, in_channels: int, out_channels: int, stride: int, residual: bool) -> None:
        super().__init__()
        self.residual = residual
        self.stride = stride
        self.extra_channels = out_channels - in_channels
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def shortcut(self, x):
        """Parameter-free shortcut ("option A" in the ResNet paper).

        When a block halves the image size and doubles the channels, the input is
        subsampled and padded with zero channels so it can be added to the output.
        Because it has no weights, ResNet-20 and Plain-20 have exactly the same parameters.
        """
        if self.stride != 1:
            x = x[:, :, :: self.stride, :: self.stride]
        if self.extra_channels:
            half = self.extra_channels // 2
            x = F.pad(x, (0, 0, 0, 0, half, self.extra_channels - half))
        return x

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self.shortcut(x)  # the only difference between ResNet and Plain
        return F.relu(out)


class CifarResNet(nn.Module):
    """CIFAR-style ResNet with depth 6n + 2 (20, 32, 44, 56, ...)."""

    def __init__(self, depth: int = 20, residual: bool = True) -> None:
        super().__init__()
        if (depth - 2) % 6:
            raise ValueError("depth must be 6n + 2, e.g. 20 or 56")
        blocks_per_stage = (depth - 2) // 6
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        layers = []
        in_channels = 16
        for out_channels, stride in ((16, 1), (32, 2), (64, 2)):
            for index in range(blocks_per_stage):
                layers.append(
                    BasicBlock(in_channels, out_channels, stride if index == 0 else 1, residual)
                )
                in_channels = out_channels
        self.stages = nn.Sequential(*layers)
        self.fc = nn.Linear(64, 10)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, images):
        out = F.relu(self.bn1(self.conv1(images)))
        out = self.stages(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


RUNS = {
    "resnet20": {"label": "ResNet-20", "build": lambda: CifarResNet(20, residual=True)},
    "plain20": {"label": "Plain-20 (no skip connections)", "build": lambda: CifarResNet(20, residual=False)},
    "resnet56": {"label": "ResNet-56", "build": lambda: CifarResNet(56, residual=True)},
    "plain56": {"label": "Plain-56 (no skip connections)", "build": lambda: CifarResNet(56, residual=False)},
    "mlp": {"label": "MLP (Task 1)", "build": lambda: CIFAR10MLP((512, 256))},
}
DEFAULT_RUNS = ["resnet20", "plain20", "mlp"]  # resnet56/plain56 are optional (slow on CPU)
COLORS = {"resnet20": "C0", "plain20": "C3", "resnet56": "C2", "plain56": "C1", "mlp": "C4", "cnn": "C5"}


def first_and_last_weights(model: nn.Module) -> tuple[nn.Parameter, nn.Parameter]:
    """Weights of the first and last conv/linear layer, used to track gradient sizes."""
    layers = [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    return layers[0].weight, layers[-1].weight


# --------------------------------------------------------------------------- training


def train_one_epoch(model, loader, optimizer, device) -> tuple[float, float, float, float]:
    """One pass over the training data. Also returns the mean gradient norm of the
    first and last layer, which shows how strongly the learning signal reaches them."""
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    first, last = first_and_last_weights(model)
    total_loss = correct = count = 0
    first_norms, last_norms = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()
        first_norms.append(first.grad.norm().item())
        last_norms.append(last.grad.norm().item())
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.size(0)
    return total_loss / count, correct / count, float(np.mean(first_norms)), float(np.mean(last_norms))


def paths_for(name: str, args) -> dict[str, Path]:
    return {
        "final": Path(args.checkpoint_dir) / f"task4_{name}.pt",
        "last": Path(args.checkpoint_dir) / f"task4_{name}_last.pt",
        "json": Path(args.output_dir) / f"task4_run_{name}.json",
    }


def train_run(name, train_loader, validation_loader, device, args) -> dict:
    """Train one model, saving a resumable checkpoint after every epoch."""
    paths = paths_for(name, args)
    seed_everything(args.seed)
    model = RUNS[name]["build"]().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    keys = ("train_loss", "train_accuracy", "validation_loss", "validation_accuracy",
            "grad_norm_first_layer", "grad_norm_last_layer")
    history = {key: [] for key in keys}
    best_validation_loss, best_state, start_epoch, seconds = float("inf"), None, 1, 0.0

    if paths["last"].exists():
        state = torch.load(paths["last"], map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best_state = state["history"], state["best_state"]
        best_validation_loss, seconds = state["best_validation_loss"], state["seconds"]
        start_epoch = state["epoch"] + 1
        print(f"  resuming from epoch {start_epoch}")

    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(start_epoch, args.epochs + 1):
        start = time.perf_counter()
        train_loss, train_acc, grad_first, grad_last = train_one_epoch(model, train_loader, optimizer, device)
        validation_loss, validation_acc = _run_epoch(model, validation_loader, loss_fn, device)
        seconds += time.perf_counter() - start
        for key, value in zip(keys, (train_loss, train_acc, validation_loss, validation_acc, grad_first, grad_last)):
            history[key].append(value)
        if validation_loss < best_validation_loss:
            best_validation_loss, best_state = validation_loss, copy.deepcopy(model.state_dict())
        print(
            f"    epoch {epoch:02d}/{args.epochs}: train loss {train_loss:.3f} acc {train_acc:.3f} | "
            f"val loss {validation_loss:.3f} acc {validation_acc:.3f} | "
            f"grad first {grad_first:.4f} last {grad_last:.4f}"
        )
        paths["last"].parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
             "history": history, "best_state": best_state,
             "best_validation_loss": best_validation_loss, "seconds": seconds},
            paths["last"],
        )

    # Final checkpoint: weights after the last epoch and at the lowest validation loss.
    torch.save({"last": model.state_dict(), "best": best_state}, paths["final"])
    paths["last"].unlink(missing_ok=True)
    return {"history": history, "seconds_per_epoch": round(seconds / args.epochs, 1)}


def evaluate_checkpoint(name, test_loader, device, args) -> dict:
    """Load the saved weights and score them on the test set (no training)."""
    weights = torch.load(paths_for(name, args)["final"], map_location=device)
    model = RUNS[name]["build"]().to(device)
    results = {}
    for which in ("last", "best"):
        model.load_state_dict(weights[which])
        _, accuracy = _run_epoch(model, test_loader, nn.CrossEntropyLoss(), device)
        results[which] = accuracy
    return {
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "state_dict_mib": round(model_size_bytes(model) / 2**20, 2),
        "test_accuracy_last_epoch": round(results["last"], 4),
        "test_accuracy_best_validation_epoch": round(results["best"], 4),
    }


# --------------------------------------------------------------------------- figures


def plot_curves(results: dict, names: list[str], path: Path, title: str) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in names:
        history = results[name]["history"]
        epochs = np.arange(1, len(history["train_loss"]) + 1)
        for axis, metric in zip(axes, ("loss", "accuracy")):
            axis.plot(epochs, history[f"train_{metric}"], color=COLORS[name], linestyle="-")
            axis.plot(epochs, history[f"validation_{metric}"], color=COLORS[name], linestyle="--")
        axes[0].plot([], [], color=COLORS[name], label=results[name]["summary"]["label"])
    axes[0].plot([], [], color="gray", linestyle="-", label="train")
    axes[0].plot([], [], color="gray", linestyle="--", label="validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    figure.suptitle(title)
    figure.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=9, frameon=False)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_gradients(results: dict, names: list[str], path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in names:
        history = results[name]["history"]
        epochs = np.arange(1, len(history["train_loss"]) + 1)
        label = results[name]["summary"]["label"]
        axes[0].plot(epochs, history["grad_norm_first_layer"], color=COLORS[name], label=label)
        axes[1].plot(epochs, history["grad_norm_last_layer"], color=COLORS[name], label=label)
    axes[0].set(title="First conv layer", xlabel="Epoch", ylabel="Mean gradient norm (log scale)", yscale="log")
    axes[1].set(title="Last (fully connected) layer", xlabel="Epoch", ylabel="Mean gradient norm (log scale)", yscale="log")
    for axis in axes:
        axis.grid(alpha=0.25, which="both")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.legend(fontsize=9)
    figure.suptitle("How strongly the learning signal reaches each end of the network")
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_comparison(rows: list[dict], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for row in rows:
        axis.scatter(row["parameters"], row["test_accuracy_last_epoch"] * 100, s=60, color=COLORS[row["run"]])
        axis.annotate(row["label"], (row["parameters"], row["test_accuracy_last_epoch"] * 100),
                      textcoords="offset points", xytext=(8, -3), fontsize=9)
    axis.set(xscale="log", xlabel="Trainable parameters (log scale)", ylabel="Test accuracy (%)",
             title="Accuracy vs model size (same training protocol)")
    axis.grid(alpha=0.25, which="both")
    axis.margins(x=0.35, y=0.15)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


# --------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="figures")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, choices=list(RUNS))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--validation-size", type=int, default=5000)
    parser.add_argument("--max-train-samples", type=int, default=None, help="subsample training data for a quick test")
    parser.add_argument("--plots-only", action="store_true", help="never train; use saved results only")
    parser.add_argument("--force", action="store_true", help="retrain the selected runs from scratch")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    device = choose_device(args.device)
    print(f"Device: {device}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Same stratified split as Task 2, so the Task 2 baseline CNN is directly comparable.
    train_dataset, test_dataset = load_cifar10(args.data_dir)
    labels = np.asarray(train_dataset.targets)
    train_indices, validation_indices = train_test_split(
        np.arange(len(labels)), test_size=args.validation_size, stratify=labels, random_state=args.seed
    )
    if args.max_train_samples:
        train_indices = train_indices[: args.max_train_samples]
    train_loader = _loader(train_dataset, train_indices, args.batch_size, True, args.seed)
    validation_loader = _loader(train_dataset, validation_indices, args.batch_size, False, args.seed)
    test_loader = _loader(test_dataset, np.arange(len(test_dataset)), args.batch_size, False, args.seed)

    results = {}
    for name in args.runs:
        paths = paths_for(name, args)
        if args.force and not args.plots_only:
            for path in paths.values():  # start clean: no stale results, no old partial run
                path.unlink(missing_ok=True)
        # An unfinished `_last` checkpoint is newer than any finished result: resume it.
        trained = paths["final"].exists() and paths["json"].exists() and not paths["last"].exists()
        if trained:
            print(f"{name}: loading saved weights (no training)")
            result = json.loads(paths["json"].read_text(encoding="utf-8"))
        elif args.plots_only:
            print(f"{name}: no saved results, skipped (--plots-only)")
            continue
        else:
            print(f"{name}: training {RUNS[name]['label']}")
            trained_run = train_run(name, train_loader, validation_loader, device, args)
            result = {"history": trained_run["history"],
                      "summary": {"seconds_per_epoch": trained_run["seconds_per_epoch"]}}
        # The test scores always come from the saved checkpoint, so they match the weights on disk.
        history = result["history"]
        result["summary"] = {
            "run": name,
            "label": RUNS[name]["label"],
            **evaluate_checkpoint(name, test_loader, device, args),
            "epochs": len(history["train_loss"]),
            "min_validation_loss": round(min(history["validation_loss"]), 4),
            "best_validation_accuracy": round(max(history["validation_accuracy"]), 4),
            "final_train_accuracy": round(history["train_accuracy"][-1], 4),
            "final_validation_accuracy": round(history["validation_accuracy"][-1], 4),
            "seconds_per_epoch": result["summary"]["seconds_per_epoch"],
        }
        paths["json"].write_text(json.dumps(result, indent=2), encoding="utf-8")
        results[name] = result
        print(f"  {result['summary']}")

    # The Task 1 CNN under the same protocol was already trained in Task 2.
    baseline_path = output_dir / "task2_run_baseline.json"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        summary = baseline["summary"]
        results["cnn"] = {"history": baseline["history"], "summary": {
            "run": "cnn", "label": "CNN (Task 1)", "parameters": summary["parameters"],
            "state_dict_mib": summary["state_dict_mib"],
            "test_accuracy_last_epoch": summary["test_accuracy_last_epoch"],
            "test_accuracy_best_validation_epoch": summary["test_accuracy_best_validation_epoch"],
            "epochs": summary["epochs"], "min_validation_loss": summary["min_validation_loss"],
            "best_validation_accuracy": summary["best_validation_accuracy"],
            "final_train_accuracy": summary["final_train_accuracy"],
            "final_validation_accuracy": summary["final_validation_accuracy"],
            "seconds_per_epoch": summary["seconds_per_epoch"]}}

    rows = [result["summary"] for result in results.values()]
    if rows:
        with (output_dir / "task4_summary.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        plot_comparison(rows, output_dir / "task4_comparison.png")
    for depth in ("20", "56"):
        pair = [name for name in (f"resnet{depth}", f"plain{depth}") if name in results]
        if pair:
            plot_curves(results, pair, output_dir / f"task4_resnet_vs_plain{depth}.png",
                        f"ResNet-{depth} vs the same network without skip connections")
            plot_gradients(results, pair, output_dir / f"task4_gradient_norms{depth}.png")
    print(f"Figures and summary written to {output_dir}")


if __name__ == "__main__":
    main()
