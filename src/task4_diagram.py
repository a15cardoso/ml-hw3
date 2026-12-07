"""Draw the Task 4 architecture diagram: plain block, residual block, and the ResNet-20 layout."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

COLORS = {"conv": "#cfe2f3", "bn": "#fff2cc", "relu": "#d9ead3", "io": "#eeeeee", "stage": "#e6d7f2", "head": "#f4cccc"}


def box(axis, x, y, text, kind, width=2.2, height=0.5):
    axis.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                  boxstyle="round,pad=0.03", facecolor=COLORS[kind], edgecolor="#444444"))
    axis.text(x, y, text, ha="center", va="center", fontsize=9)


def arrow(axis, start, end, **kwargs):
    kwargs.setdefault("color", "#444444")
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, **kwargs))


def draw_block(axis, x, title, residual):
    steps = [("x (input)", "io"), ("Conv 3×3", "conv"), ("BatchNorm", "bn"), ("ReLU", "relu"),
             ("Conv 3×3", "conv"), ("BatchNorm", "bn")]
    ys = [9.0 - 1.0 * i for i in range(len(steps))]
    for (text, kind), y in zip(steps, ys):
        box(axis, x, y, text, kind)
    for upper, lower in zip(ys, ys[1:]):
        arrow(axis, (x, upper - 0.25), (x, lower + 0.25))
    y_add = ys[-1] - 1.0
    if residual:
        axis.add_patch(plt.Circle((x, y_add), 0.25, facecolor="white", edgecolor="#444444"))
        axis.text(x, y_add, "+", ha="center", va="center", fontsize=13)
        arrow(axis, (x, ys[-1] - 0.25), (x, y_add + 0.25))
        # skip connection: from the input, down the right side, into the "+"
        side = x + 1.6
        axis.plot([x + 1.1, side, side], [ys[0], ys[0], y_add], color="#c0392b", linestyle="--", linewidth=1.5)
        arrow(axis, (side, y_add), (x + 0.25, y_add), color="#c0392b")
        axis.text(side + 0.3, (ys[0] + y_add) / 2, "skip connection (identity: x)", ha="center",
                  va="center", fontsize=8.5, color="#c0392b", rotation=90)
        y_relu = y_add - 1.0
        arrow(axis, (x, y_add - 0.25), (x, y_relu + 0.25))
        output = "F(x) + x"
    else:
        y_relu = y_add
        arrow(axis, (x, ys[-1] - 0.25), (x, y_relu + 0.25))
        output = "F(x)"
    box(axis, x, y_relu, "ReLU", "relu")
    box(axis, x, y_relu - 1.0, f"output = ReLU({output})", "io", width=2.6)
    arrow(axis, (x, y_relu - 0.25), (x, y_relu - 0.75))
    axis.text(x, 9.8, title, ha="center", va="center", fontsize=11, fontweight="bold")


def draw_network(axis, x):
    rows = [
        ("Input image 32×32×3", "io"),
        ("Conv 3×3, 16 + BN + ReLU", "conv"),
        ("Stage 1: 3 blocks, 16 channels, 32×32", "stage"),
        ("Stage 2: 3 blocks, 32 channels, 16×16", "stage"),
        ("Stage 3: 3 blocks, 64 channels, 8×8", "stage"),
        ("Global average pooling → 64", "head"),
        ("Fully connected 64 → 10 classes", "head"),
    ]
    ys = [9.0 - 1.15 * i for i in range(len(rows))]
    for (text, kind), y in zip(rows, ys):
        box(axis, x, y, text, kind, width=3.6, height=0.6)
    for upper, lower in zip(ys, ys[1:]):
        arrow(axis, (x, upper - 0.3), (x, lower + 0.3))
    axis.text(x, 9.8, "Whole network (ResNet-20 / Plain-20)", ha="center", va="center", fontsize=11, fontweight="bold")
    axis.text(x, ys[-1] - 0.95,
              "Depth = 1 conv + 9 blocks × 2 conv + 1 FC = 20 layers\n"
              "First block of stages 2 and 3 uses stride 2 (halves the size).\n"
              "ResNet-20 and Plain-20 differ only in the block type;\n"
              "both have 269,722 parameters.",
              ha="center", va="top", fontsize=8.5)


def main() -> None:
    figure, axis = plt.subplots(figsize=(14, 7.5))
    draw_block(axis, 1.5, "Plain block", residual=False)
    draw_block(axis, 5.5, "Residual block", residual=True)
    draw_network(axis, 11.0)
    axis.set_xlim(-0.2, 13.2)
    axis.set_ylim(0.6, 10.3)
    axis.axis("off")
    path = Path("figures") / "task4_architecture.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
