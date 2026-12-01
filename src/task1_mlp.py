"""Train, tune, and evaluate the Task 1 MLP on CIFAR-10."""

import argparse

from torch import nn

from task1_common import run_task1_model


class CIFAR10MLP(nn.Module):
    def __init__(self, hidden_sizes: tuple[int, int] = (256, 128)) -> None:
        super().__init__()
        first_hidden, second_hidden = hidden_sizes
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, first_hidden),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(first_hidden, second_hidden),
            nn.ReLU(),
            nn.Linear(second_hidden, 10),
        )

    def forward(self, images):
        return self.layers(images)

    def first_layer_weights(self):
        return self.layers[1].weight


CONFIGURATIONS = [
    {"hidden_sizes": (256, 128), "learning_rate": 0.001, "weight_decay": 0.0001},
    {"hidden_sizes": (512, 256), "learning_rate": 0.0005, "weight_decay": 0.0001},
]


def build_model(config: dict) -> CIFAR10MLP:
    return CIFAR10MLP(config["hidden_sizes"])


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
    run_task1_model("mlp", build_model, CONFIGURATIONS, args)


if __name__ == "__main__":
    main()