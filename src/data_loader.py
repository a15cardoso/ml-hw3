"""CIFAR-10 dataset helpers shared by the assignment scripts."""

from pathlib import Path

from torch.utils.data import Dataset
from torchvision import datasets, transforms

CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def load_cifar10(data_dir: str | Path = "data") -> tuple[Dataset, Dataset]:
    """Download CIFAR-10 if needed and return normalized train and test datasets."""
    data_dir = Path(data_dir)
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    train_dataset = datasets.CIFAR10(
        root=str(data_dir), train=True, download=True, transform=transform
    )
    test_dataset = datasets.CIFAR10(
        root=str(data_dir), train=False, download=True, transform=transform
    )
    return train_dataset, test_dataset
