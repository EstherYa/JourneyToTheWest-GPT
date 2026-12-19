import re
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

log_file = Path("training.log")

fig, ax = plt.subplots(figsize=(9, 5))

def update(frame):
    if not log_file.exists():
        return

    text = log_file.read_text()

    results = re.findall(
        r"step (\d+): train loss ([\d.]+), val loss ([\d.]+)",
        text
    )

    if not results:
        return

    steps = [int(r[0]) for r in results]
    train_loss = [float(r[1]) for r in results]
    val_loss = [float(r[2]) for r in results]

    ax.clear()

    ax.plot(steps, train_loss, "o-",
            label="Train Loss", color="royalblue")

    ax.plot(steps, val_loss, "o-",
            label="Validation Loss", color="orange")

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title("GPT Training Loss")
    ax.legend()
    ax.grid(alpha=0.2)

animation = FuncAnimation(
    fig, update, interval=2000,
    cache_frame_data=False
)

plt.tight_layout()
plt.show()