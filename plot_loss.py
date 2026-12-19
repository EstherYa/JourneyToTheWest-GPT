"""Watch an experiment's evaluation loss (defaults to training.log)."""
import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

LOSS_PATTERN = re.compile(
    r"^step (\d+): train loss ([\d.]+), val loss ([\d.]+)", re.MULTILINE
)


def read_losses(log_file):
    if not log_file.exists():
        return []
    return [
        (int(step), float(train), float(val))
        for step, train, val in LOSS_PATTERN.findall(
            log_file.read_text(encoding="utf-8", errors="replace")
        )
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_file", nargs="?", type=Path, default=Path("training.log"))
    args = parser.parse_args()
    log_file = args.log_file
    fig, ax = plt.subplots(figsize=(9, 5))

    def update(_frame):
        rows = read_losses(log_file)
        ax.clear()
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Cross-entropy loss")
        ax.set_title(f"GPT Training Loss — {log_file.name}")
        ax.grid(alpha=0.2)
        if rows:
            steps, train, val = zip(*rows)
            ax.plot(steps, train, "o-", label="Train Loss", color="royalblue")
            ax.plot(steps, val, "o-", label="Validation Loss", color="orange")
            ax.legend()
        else:
            ax.text(0.5, 0.5, "Waiting for evaluation records...",
                    ha="center", va="center", transform=ax.transAxes)

    update(0)
    animation = FuncAnimation(fig, update, interval=2000, cache_frame_data=False)
    plt.tight_layout()
    plt.show()
    return animation


if __name__ == "__main__":
    main()
