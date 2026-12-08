import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


# ==========================================
# 1. Setup, Reproducibility & Device
# ==========================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths relative to this file, so the script works from any folder:
# figures go to src/task3_figures/ and the dataset is shared with the other tasks in data/.
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "task3_figures")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(FIG_DIR, exist_ok=True)

CIFAR10_CLASSES = (
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
)

# Standard CIFAR-10 normalization statistics
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)


# ==========================================
# 2. Demonstrate Individual Augmentations
# ==========================================
def visualize_augmentations():
    """
    Demonstrates each required transformation on a single CIFAR-10 sample:
    Random Crop, Rotation, Zoom/Resize, Horizontal Flip, and Vertical Flip.
    """
    raw_dataset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=True)

    # Pick a clear image (e.g., index 4 is an automobile, index 6 is a bird, index 7 is a horse)
    sample_img, label_idx = raw_dataset[7]
    class_name = CIFAR10_CLASSES[label_idx]

    # Define individual transformations requested in Task 3
    individual_transforms = {
        "Original": transforms.Compose([]),
        "Random Crop\n(Pad=4, 32x32)": transforms.RandomCrop(32, padding=4),
        "Rotation\n(25 degrees)": transforms.RandomRotation(degrees=(25, 25)),
        "Zoom / Resize\n(Scale 0.6-0.75)": transforms.RandomResizedCrop(32, scale=(0.6, 0.75)),
        "Horizontal Flip": transforms.RandomHorizontalFlip(p=1.0),
        "Vertical Flip": transforms.RandomVerticalFlip(p=1.0),
    }

    fig, axes = plt.subplots(1, len(individual_transforms), figsize=(16, 3.5))
    fig.suptitle(f"Data Augmentation Transformations on CIFAR-10 Sample ('{class_name}')", fontsize=14,
                 fontweight='bold')

    for ax, (title, transform) in zip(axes, individual_transforms.items()):
        transformed_img = transform(sample_img)
        ax.imshow(transformed_img)
        ax.set_title(title, fontsize=10)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "augmentation_examples.png"), dpi=300)
    plt.close(fig)


# ==========================================
# 3. DataLoaders (Baseline vs. Augmented)
# ==========================================
def get_dataloaders(batch_size=128):
    # Standard transform (No Augmentation)
    transform_plain = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    ])

    # Augmented transform combining the requested transformations
    # Note: Vertical flip is included as requested in the prompt, though with low p=0.1
    # since upside-down objects are rare in natural CIFAR-10 test images.
    transform_augmented = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomRotation(degrees=15),
        transforms.RandomResizedCrop(32, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    ])

    train_set_plain = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=transform_plain
    )
    train_set_aug = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=transform_augmented
    )
    test_set = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=transform_plain
    )

    loader_plain = DataLoader(train_set_plain, batch_size=batch_size, shuffle=True, num_workers=2)
    loader_aug = DataLoader(train_set_aug, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2)

    return loader_plain, loader_aug, test_loader


# ==========================================
# 4. CNN Architecture (>= 4 layers, >= 3x3 kernels)
# ==========================================
class CIFAR10_CNN(nn.Module):
    def __init__(self):
        super(CIFAR10_CNN, self).__init__()
        self.features = nn.Sequential(
            # Block 1: Conv1 (3x3)
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            # Block 2: Conv2 (3x3) + Pool
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # Output: 64 x 16 x 16

            # Block 3: Conv3 (3x3)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            # Block 4: Conv4 (3x3) + Pool
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # Output: 128 x 8 x 8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ==========================================
# 5. Training & Evaluation Routines (Updated with Timing & Best-Epoch Tracking)
# ==========================================
def train_and_evaluate(model, train_loader, test_loader, epochs=25, lr=0.001, label="Model"):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}

    start_time = time.time()
    for epoch in range(epochs):
        # --- Training ---
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total

        # --- Evaluation ---
        test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion)
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        print(f"[{label}] Epoch {epoch + 1:02d}/{epochs:02d} | "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")

    total_time = time.time() - start_time
    _, final_acc, y_true, y_pred = evaluate(model, test_loader, criterion)

    stats = {
        'total_time': total_time,
        'time_per_epoch': total_time / epochs,
        'final_train_acc': history['train_acc'][-1],
        'final_test_acc': final_acc,
        'best_test_acc': max(history['test_acc']),
        'best_epoch': int(np.argmax(history['test_acc']) + 1),
        'generalization_gap': history['train_acc'][-1] - final_acc
    }
    return history, stats, y_true, y_pred


def evaluate(model, loader, criterion):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    return running_loss / total, 100.0 * correct / total, np.array(all_targets), np.array(all_preds)


# ==========================================
# 6. Supporting Figures & Analysis
# ==========================================
def plot_comparison_results(hist_plain, hist_aug, y_true, pred_plain, pred_aug):
    epochs = range(1, len(hist_plain['train_acc']) + 1)

    # --- Figure 1: Training & Test Accuracy / Loss Curves ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy subplot
    axes[0].plot(epochs, hist_plain['train_acc'], 'b--', label='No Aug - Train Acc')
    axes[0].plot(epochs, hist_plain['test_acc'], 'b-', linewidth=2, label='No Aug - Test Acc')
    axes[0].plot(epochs, hist_aug['train_acc'], 'g--', label='Augmented - Train Acc')
    axes[0].plot(epochs, hist_aug['test_acc'], 'g-', linewidth=2, label='Augmented - Test Acc')
    axes[0].set_title('Accuracy Comparison: With vs. Without Augmentation', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss subplot
    axes[1].plot(epochs, hist_plain['train_loss'], 'b--', label='No Aug - Train Loss')
    axes[1].plot(epochs, hist_plain['test_loss'], 'b-', linewidth=2, label='No Aug - Test Loss')
    axes[1].plot(epochs, hist_aug['train_loss'], 'g--', label='Augmented - Train Loss')
    axes[1].plot(epochs, hist_aug['test_loss'], 'g-', linewidth=2, label='Augmented - Test Loss')
    axes[1].set_title('Loss Comparison: With vs. Without Augmentation', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Cross-Entropy Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "training_comparison.png"), dpi=300)
    plt.close(fig)

    # --- Figure 2: Side-by-Side Confusion Matrices ---
    cm_plain = confusion_matrix(y_true, pred_plain, normalize='true') * 100
    cm_aug = confusion_matrix(y_true, pred_aug, normalize='true') * 100

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    sns.heatmap(cm_plain, annot=True, fmt='.1f', cmap='Blues', cbar=False,
                xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES, ax=axes[0])
    axes[0].set_title('Confusion Matrix: Without Augmentation (%)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Predicted Label')
    axes[0].set_ylabel('True Label')

    sns.heatmap(cm_aug, annot=True, fmt='.1f', cmap='Greens', cbar=False,
                xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES, ax=axes[1])
    axes[1].set_title('Confusion Matrix: With Augmentation (%)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Predicted Label')
    axes[1].set_ylabel('True Label')

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "confusion_matrices.png"), dpi=300)
    plt.close(fig)

    # --- Figure 3: Per-Class Accuracy Bar Chart ---
    class_acc_plain = cm_plain.diagonal()
    class_acc_aug = cm_aug.diagonal()

    x = np.arange(len(CIFAR10_CLASSES))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 5))
    rects1 = ax.bar(x - width / 2, class_acc_plain, width, label='Without Augmentation', color='#4C72B0')
    rects2 = ax.bar(x + width / 2, class_acc_aug, width, label='With Augmentation', color='#55A868')

    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Per-Class Test Accuracy: Impact of Data Augmentation', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(CIFAR10_CLASSES, rotation=20)
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "per_class_accuracy.png"), dpi=300)
    plt.close(fig)


# ==========================================
# 7. Main Execution (Updated Report Printer)
# ==========================================
if __name__ == "__main__":
    EPOCHS = 20
    BATCH_SIZE = 128
    LR = 0.001

    print("Generating augmentation examples figure...")
    visualize_augmentations()

    loader_plain, loader_aug, test_loader = get_dataloaders(batch_size=BATCH_SIZE)

    # Train CNN WITHOUT Augmentation
    print("\n--- Training CNN WITHOUT Augmentation ---")
    set_seed(42)
    model_plain = CIFAR10_CNN()
    hist_plain, stats_plain, y_true, pred_plain = train_and_evaluate(
        model_plain, loader_plain, test_loader, epochs=EPOCHS, lr=LR, label="No-Aug"
    )

    # Train CNN WITH Augmentation
    print("\n--- Training CNN WITH Augmentation ---")
    set_seed(42)
    model_aug = CIFAR10_CNN()
    hist_aug, stats_aug, _, pred_aug = train_and_evaluate(
        model_aug, loader_aug, test_loader, epochs=EPOCHS, lr=LR, label="Augmented"
    )

    # Generate Figures
    plot_comparison_results(hist_plain, hist_aug, y_true, pred_plain, pred_aug)

    # ==========================================
    # PRINT ALL REPORT METRICS
    # ==========================================
    num_params = sum(p.numel() for p in model_plain.parameters() if p.requires_grad)
    cm_plain = confusion_matrix(y_true, pred_plain, normalize='true') * 100
    cm_aug = confusion_matrix(y_true, pred_aug, normalize='true') * 100

    print("\n" + "=" * 60)
    print("REPORT SUMMARY METRICS (COPY-PASTE INTO MARKDOWN)")
    print("=" * 60)
    print(f"Device used:          {device}")
    print(f"Trainable parameters: {num_params:,}")
    print("-" * 60)
    print(f"{'Metric':<28} | {'No Aug':<12} | {'Augmented':<12}")
    print("-" * 60)
    print(
        f"{'Final Train Accuracy':<28} | {stats_plain['final_train_acc']:>10.2f}% | {stats_aug['final_train_acc']:>10.2f}%")
    print(
        f"{'Final Test Accuracy':<28} | {stats_plain['final_test_acc']:>10.2f}% | {stats_aug['final_test_acc']:>10.2f}%")
    print(f"{'Best Test Accuracy':<28} | {stats_plain['best_test_acc']:>10.2f}% | {stats_aug['best_test_acc']:>10.2f}%")
    print(f"{'Best Epoch':<28} | {stats_plain['best_epoch']:>11d} | {stats_aug['best_epoch']:>11d}")
    print(
        f"{'Train-Test Gap (Final)':<28} | {stats_plain['generalization_gap']:>10.2f}pp | {stats_aug['generalization_gap']:>10.2f}pp")
    print(f"{'Total Training Time (s)':<28} | {stats_plain['total_time']:>10.2f}s | {stats_aug['total_time']:>10.2f}s")
    print(
        f"{'Avg Time / Epoch (s)':<28} | {stats_plain['time_per_epoch']:>10.2f}s | {stats_aug['time_per_epoch']:>10.2f}s")
    print("-" * 60)
    print(
        f"Net Test Acc Difference (Aug - No Aug): {stats_aug['final_test_acc'] - stats_plain['final_test_acc']:+.2f} pp")

    print("\n--- PER-CLASS TEST ACCURACY (%) ---")
    print(f"{'Class':<12} | {'No Aug':<8} | {'Augmented':<10} | {'Diff (pp)':<10}")
    print("-" * 48)
    for i, cls_name in enumerate(CIFAR10_CLASSES):
        acc_p = cm_plain[i, i]
        acc_a = cm_aug[i, i]
        print(f"{cls_name:<12} | {acc_p:>7.1f}% | {acc_a:>9.1f}% | {acc_a - acc_p:>+9.1f}")

    # Find top 3 most confused pairs in the Augmented model (off-diagonal)
    cm_aug_off = cm_aug.copy()
    np.fill_diagonal(cm_aug_off, -1)
    print("\n--- TOP 3 CONFUSED CLASS PAIRS (AUGMENTED MODEL) ---")
    for _ in range(3):
        idx = np.unravel_index(np.argmax(cm_aug_off), cm_aug_off.shape)
        true_cls, pred_cls = CIFAR10_CLASSES[idx[0]], CIFAR10_CLASSES[idx[1]]
        print(f"True '{true_cls}' misclassified as '{pred_cls}': "
              f"{cm_aug_off[idx]:.1f}% (vs. {cm_plain[idx]:.1f}% without aug)")
        cm_aug_off[idx] = -1