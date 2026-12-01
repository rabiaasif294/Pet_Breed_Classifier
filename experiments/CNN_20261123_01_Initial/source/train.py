
import csv

import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib.pyplot as plt

from src.Config import Config
from src.dataset import get_dataloaders
from src.model import PetCNN


# ==========================================
# TRAIN ONE EPOCH
# ==========================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device
):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

    average_loss = total_loss / total

    accuracy = correct / total

    return average_loss, accuracy


# ==========================================
# VALIDATION
# ==========================================

def evaluate(model, loader, criterion, device):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    average_loss = total_loss / total

    accuracy = correct / total

    return average_loss, accuracy


# ==========================================
# SAVE TRAINING RESULTS
# ==========================================

def save_results(history):

    Config.RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save CSV
    with open(
        Config.TRAINING_HISTORY_PATH,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )

        writer.writeheader()

        writer.writerows(history)

    epochs = [item["epoch"] for item in history]

    train_losses = [
        item["train_loss"] for item in history
    ]

    val_losses = [
        item["val_loss"] for item in history
    ]

    train_acc = [
        item["train_accuracy"] for item in history
    ]

    val_acc = [
        item["val_accuracy"] for item in history
    ]

    # Loss graph
    plt.figure(figsize=Config.TRAINING_FIGSIZE)

    plt.plot(
        epochs,
        train_losses,
        marker="o",
        label="Training Loss"
    )

    plt.plot(
        epochs,
        val_losses,
        marker="o",
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")

    plt.legend()
    plt.grid(True)

    plt.savefig(
        Config.LOSS_GRAPH_PATH,
        dpi=Config.PLOT_DPI
    )

    plt.close()

    # Accuracy graph
    plt.figure(figsize=Config.TRAINING_FIGSIZE)

    plt.plot(
        epochs,
        train_acc,
        marker="o",
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        val_acc,
        marker="o",
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")

    plt.legend()
    plt.grid(True)

    plt.savefig(
        Config.ACCURACY_GRAPH_PATH,
        dpi=Config.PLOT_DPI
    )

    plt.close()

    print("\nTraining history saved.")


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def main():

    # Set random seed
    torch.manual_seed(Config.RANDOM_SEED)

    # Select device
    device = Config.get_device()

    print("\nUsing device:", device)

    # Create folders
    Config.OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    Config.RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load datasets
    print("\nLoading datasets...")

    (
        train_loader,
        val_loader,
        test_loader,
        class_names,
        num_classes
    ) = get_dataloaders()

    print("Dataset:", Config.DATASET_NAME)

    print("Number of classes:", num_classes)

    print("Training images:", len(train_loader.dataset))

    print("Validation images:", len(val_loader.dataset))

    print("Test images:", len(test_loader.dataset))

    # Initialize model
    model = PetCNN(
        num_classes=num_classes
    ).to(device)

    # Loss function
    criterion = getattr(
        nn,
        Config.LOSS_FUNCTION
    )()

    # Optimizer
    optimizer_class = getattr(
        optim,
        Config.OPTIMIZER
    )

    optimizer = optimizer_class(
        model.parameters(),
        lr=Config.LEARNING_RATE
    )

    history = []

    best_val_loss = float("inf")

    print("\nStarting model training...")

    # Training loop
    for epoch in range(Config.EPOCHS):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        epoch_results = {

            "epoch": epoch + 1,

            "train_loss": train_loss,

            "train_accuracy": train_accuracy,

            "val_loss": val_loss,

            "val_accuracy": val_accuracy

        }

        history.append(epoch_results)

        print(
            f"\nEpoch [{epoch + 1}/{Config.EPOCHS}]"
        )

        print(
            f"Training Loss: {train_loss:.4f}"
        )

        print(
            f"Training Accuracy: {train_accuracy * 100:.2f}%"
        )

        print(
            f"Validation Loss: {val_loss:.4f}"
        )

        print(
            f"Validation Accuracy: {val_accuracy * 100:.2f}%"
        )

        # Save best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(

                {

                    "epoch": epoch + 1,

                    "model_state_dict": model.state_dict(),

                    "val_loss": val_loss,

                    "val_accuracy": val_accuracy,

                    "class_names": class_names,

                    "num_classes": num_classes

                },

                Config.MODEL_PATH

            )

            print("Best model saved!")

    # Save results
    save_results(history)

    print("\nTraining completed!")

    print(
        "Best validation loss:",
        round(best_val_loss, 4)
    )

    print("Model saved at:", Config.MODEL_PATH)


if __name__ == "__main__":

    main()
