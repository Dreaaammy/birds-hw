import argparse
import csv
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("histories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # При 160 dpi два графика занимают 1440 × 640 пикселей.
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    styles = ["o-", "s--", "^:", "D-."]
    labels = {
        "a_bce": "A · BCE", "b_dice": "B · BCE + Dice",
        "c_color": "C · BCE + Dice + цвет",
        "c_color_9ep": "C · 9 эпох", "c_color_15ep": "C · 15 эпох",
        "c_color_25ep": "C · дообучение, эпохи 16–25",
    }
    for i, path in enumerate(args.histories):
        with path.open() as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"В логе нет завершённых эпох: {path}")
        name = path.parent.name.rsplit("-", 3)[0] if path.name == "history.csv" else path.stem
        epochs = [int(row["epoch"]) for row in rows]
        for ax, metric in zip(axes, ["train_loss", "val_iou"], strict=True):
            values = [float(row[metric]) for row in rows]
            ax.plot(epochs, values, styles[i % len(styles)], label=labels.get(name, name))

    for ax, title in zip(axes, ["Функция потерь на train", "Средний IoU на val"], strict=True):
        ax.set(xlabel="Эпоха", title=title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
