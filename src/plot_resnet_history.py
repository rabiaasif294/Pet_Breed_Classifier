
import csv
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]

HISTORY_FILE = (
    PROJECT_ROOT / "results" / "resnet18_training_history.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "resnet18_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


with open(HISTORY_FILE, "r", newline="") as file:
    history = list(csv.DictReader(file))


epochs = [
    f"{row['phase']}\n{row['epoch']}"
    for row in history
]

train_loss = [float(row["train_loss"]) for row in history]
val_loss = [float(row["val_loss"]) for row in history]

train_accuracy = [
    float(row["train_accuracy"]) for row in history
]
val_accuracy = [
    float(row["val_accuracy"]) for row in history
]


# Loss curve
plt.figure(figsize=(9, 5))
plt.plot(epochs, train_loss, marker="o", label="Training Loss")
plt.plot(epochs, val_loss, marker="o", label="Validation Loss")
plt.title("ResNet18 Training and Validation Loss")
plt.xlabel("Training Phase and Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_loss_curve.png", dpi=200)
plt.close()


# Accuracy curve
plt.figure(figsize=(9, 5))
plt.plot(epochs, train_accuracy, marker="o", label="Training Accuracy")
plt.plot(epochs, val_accuracy, marker="o", label="Validation Accuracy")
plt.title("ResNet18 Training and Validation Accuracy")
plt.xlabel("Training Phase and Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_accuracy_curve.png", dpi=200)
plt.close()


print("ResNet18 training curves generated successfully!")
print("Output folder:", OUTPUT_DIR)
