"""Training, cross-validation, and plotting helpers for Task 1."""

import csv
import io
import random
import time
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset


ModelFactory = Callable[[dict], nn.Module]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but it is not available.")
    return torch.device(requested)


def _loader(
    dataset: Dataset,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator if shuffle else None,
    )


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    sample_count = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            sample_count += batch_size

    return total_loss / sample_count, correct / sample_count


def _fit(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader | None,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
) -> tuple[dict[str, list[float]], float]:
    model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": [],
    }

    start = time.perf_counter()
    for epoch in range(epochs):
        train_loss, train_accuracy = _run_epoch(
            model, train_loader, loss_fn, device, optimizer
        )
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)

        if validation_loader is not None:
            validation_loss, validation_accuracy = _run_epoch(
                model, validation_loader, loss_fn, device
            )
            history["validation_loss"].append(validation_loss)
            history["validation_accuracy"].append(validation_accuracy)
            print(
                f"    epoch {epoch + 1:02d}/{epochs}: "
                f"val_acc={validation_accuracy:.4f}"
            )

    return history, time.perf_counter() - start


def _save_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        raise ValueError("Cannot save an empty cross-validation result.")
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cross_validate(
    model_factory: ModelFactory,
    configurations: list[dict],
    dataset: Dataset,
    labels: list[int],
    folds: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
    seed: int,
    output_path: Path,
) -> tuple[dict, int, dict[str, list[float]], float]:
    """Search configurations with stratified CV and return the best fold history."""
    if folds < 2:
        raise ValueError("Cross-validation requires at least two folds.")
    if epochs < 1:
        raise ValueError("The number of epochs must be positive.")
    if batch_size < 1:
        raise ValueError("The batch size must be positive.")

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    label_array = np.asarray(labels)
    rows = []
    selected_config = None
    selected_score = -1.0
    selected_epochs = epochs
    selected_history = None
    selected_training_seconds = 0.0

    for config_index, config in enumerate(configurations, start=1):
        print(f"  configuration {config_index}/{len(configurations)}: {config}")
        fold_accuracies = []
        fold_epochs = []
        fold_seconds = []
        best_fold_score = -1.0
        best_fold_history = None
        best_fold_seconds = 0.0

        for fold_index, (train_indices, validation_indices) in enumerate(
            splitter.split(np.zeros(len(label_array)), label_array), start=1
        ):
            seed_everything(seed + fold_index)
            train_loader = _loader(
                dataset, train_indices, batch_size, True, seed + fold_index
            )
            validation_loader = _loader(
                dataset, validation_indices, batch_size, False, seed
            )
            model = model_factory(config)
            history, training_seconds = _fit(
                model,
                train_loader,
                validation_loader,
                device,
                epochs,
                config["learning_rate"],
                config["weight_decay"],
            )
            best_epoch = int(np.argmax(history["validation_accuracy"]))
            fold_score = history["validation_accuracy"][best_epoch]
            fold_accuracies.append(fold_score)
            fold_epochs.append(best_epoch + 1)
            fold_seconds.append(training_seconds)
            print(
                f"  fold {fold_index}/{folds}: "
                f"best_val_acc={fold_score:.4f} at epoch {best_epoch + 1}"
            )
            if fold_score > best_fold_score:
                best_fold_score = fold_score
                best_fold_history = history
                best_fold_seconds = training_seconds
            del model

        mean_accuracy = float(np.mean(fold_accuracies))
        row = {
            "configuration": repr(config),
            "fold_accuracies": ";".join(f"{score:.6f}" for score in fold_accuracies),
            "mean_accuracy": mean_accuracy,
            "std_accuracy": float(np.std(fold_accuracies, ddof=1)),
            "mean_best_epoch": float(np.mean(fold_epochs)),
            "mean_training_seconds_per_fold": float(np.mean(fold_seconds)),
        }
        rows.append(row)
        if mean_accuracy > selected_score:
            selected_config = config
            selected_score = mean_accuracy
            selected_epochs = max(1, int(round(np.mean(fold_epochs))))
            selected_history = best_fold_history
            selected_training_seconds = best_fold_seconds

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _save_csv(rows, output_path)
    return (
        selected_config,
        selected_epochs,
        selected_history,
        selected_training_seconds,
    )


def fit_final_model(
    model: nn.Module,
    dataset: Dataset,
    batch_size: int,
    epochs: int,
    device: torch.device,
    learning_rate: float,
    weight_decay: float,
    seed: int,
) -> float:
    """Fit the selected model on the complete training set for selected epochs."""
    seed_everything(seed)
    train_indices = np.arange(len(dataset))
    train_loader = _loader(dataset, train_indices, batch_size, True, seed)
    _, training_seconds = _fit(
        model,
        train_loader,
        None,
        device,
        epochs,
        learning_rate,
        weight_decay,
    )
    return training_seconds


def evaluate(
    model: nn.Module, dataset: Dataset, batch_size: int, device: torch.device
) -> tuple[float, float]:
    indices = np.arange(len(dataset))
    loader = _loader(dataset, indices, batch_size, False, 0)
    return _run_epoch(model, loader, nn.CrossEntropyLoss(), device)


def model_size_bytes(model: nn.Module) -> int:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell()


def plot_history(history: dict[str, list[float]], path: Path, title: str) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["validation_loss"], label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].plot(epochs, history["train_accuracy"], label="Train")
    axes[1].plot(epochs, history["validation_accuracy"], label="Validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.25)
    figure.suptitle(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_first_layer_weights(
    weights: torch.Tensor, path: Path, title: str, max_filters: int = 64
) -> None:
    """Plot learned first-layer filters, reshaping MLP inputs as RGB images."""
    weights = weights.detach().cpu()
    if weights.ndim == 2 and weights.shape[1] == 3 * 32 * 32:
        weights = weights.reshape(-1, 3, 32, 32)
    if weights.ndim != 4:
        raise ValueError("First-layer weights must be [filters, channels, height, width].")

    weights = weights[:max_filters]
    columns = min(8, len(weights))
    rows = int(np.ceil(len(weights) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(columns * 1.5, rows * 1.5))
    axes = np.asarray(axes).reshape(rows, columns)
    for index, axis in enumerate(axes.flat):
        axis.axis("off")
        if index >= len(weights):
            continue
        image = weights[index]
        if image.shape[0] == 1:
            image = image.repeat(3, 1, 1)
        image = image[:3].permute(1, 2, 0).numpy()
        minimum, maximum = image.min(), image.max()
        image = (image - minimum) / (maximum - minimum + 1e-8)
        axis.imshow(image)
    figure.suptitle(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def run_task1_model(
    model_name: str,
    model_factory: ModelFactory,
    configurations: list[dict],
    args,
) -> None:
    from data_loader import load_cifar10

    seed_everything(args.seed)
    device = choose_device(args.device)
    print(f"Device: {device}")
    train_dataset, test_dataset = load_cifar10(args.data_dir)
    labels = train_dataset.targets
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    selected_config, selected_epochs, history, cv_training_seconds = cross_validate(
        model_factory=model_factory,
        configurations=configurations,
        dataset=train_dataset,
        labels=labels,
        folds=args.folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
        output_path=output_dir / f"task1_{model_name}_cv_results.csv",
    )
    print(
        f"Selected configuration: {selected_config}; "
        f"epochs from CV: {selected_epochs}"
    )

    model = model_factory(selected_config).to(device)
    final_training_seconds = fit_final_model(
        model=model,
        dataset=train_dataset,
        batch_size=args.batch_size,
        epochs=selected_epochs,
        device=device,
        learning_rate=selected_config["learning_rate"],
        weight_decay=selected_config["weight_decay"],
        seed=args.seed,
    )
    test_loss, test_accuracy = evaluate(model, test_dataset, args.batch_size, device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    serialized_size = model_size_bytes(model)

    plot_history(
        history,
        output_dir / f"task1_{model_name}_learning_curves.png",
        f"{model_name.upper()} best cross-validation fold",
    )
    plot_first_layer_weights(
        model.first_layer_weights(),
        output_dir / f"task1_{model_name}_first_layer_weights.png",
        f"{model_name.upper()} first-layer learned weights",
    )

    summary = {
        "model": model_name,
        "selected_configuration": repr(selected_config),
        "epochs": selected_epochs,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "parameters": parameter_count,
        "parameter_bytes_float32": parameter_count * 4,
        "state_dict_bytes": serialized_size,
        "final_training_seconds": final_training_seconds,
        "cross_validation_training_seconds_best_fold": cv_training_seconds,
    }
    summary_path = output_dir / f"task1_{model_name}_summary.csv"
    _save_csv([summary], summary_path)
    print("Final test results (test data used only after model selection):")
    for metric, value in summary.items():
        print(f"  {metric}: {value}")
