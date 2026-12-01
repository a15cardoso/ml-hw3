"""Train, tune, and evaluate the Task 1 CNN on CIFAR-10."""

import argparse

from torch import nn

from task1_common import run_task1_model


class CIFAR10CNN(nn.Module):
    def __init__(self, channels: tuple[int, int] = (32, 64)) -> None:
        super().__init__()
        first_channels, second_channels = channels
        self.features = nn.Sequential(
            nn.Conv2d(3, first_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(first_channels),
            nn.ReLU(),
            nn.Conv2d(first_channels, first_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(first_channels),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(first_channels, second_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(second_channels),
            nn.ReLU(),
            nn.Conv2d(second_channels, second_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(second_channels),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(second_channels, 10)

    def forward(self, images):
        features = self.features(images)
        return self.classifier(features.flatten(start_dim=1))

    def first_layer_weights(self):
        return self.features[0].weight


CONFIGURATIONS = [
    {"channels": (32, 64), "learning_rate": 0.001, "weight_decay": 0.0001},
    {"channels": (48, 96), "learning_rate": 0.0005, "weight_decay": 0.0001},
]


def build_model(config: dict) -> CIFAR10CNN:
    return CIFAR10CNN(config["channels"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="figures")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    run_task1_model("cnn", build_model, CONFIGURATIONS, args)


if __name__ == "__main__":
    main()