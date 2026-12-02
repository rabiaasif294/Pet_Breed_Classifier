
import random
import csv
import torch
import torch.nn as nn

from pathlib import Path
from torch.optim import Adam

from src.Config import Config
from src.dataset import get_dataloaders
from src.resnet_model import PetResNet


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):

    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / total
    accuracy = 100 * correct / total

    return average_loss, accuracy


def main():

    set_seed(Config.RANDOM_SEED)

    device = Config.get_device()
    print("Using device:", device)

    # Load the same dataset splits used by the custom CNN
    train_loader, val_loader, test_loader, class_names, num_classes = (
        get_dataloaders()
    )

    print("Number of classes:", num_classes)
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Test images:", len(test_loader.dataset))

    # Load pretrained ResNet18
    model = PetResNet(
        num_classes=num_classes,
        pretrained=True
    )

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    history = []

    output_dir = Config.OUTPUT_DIR
    results_dir = Config.RESULTS_DIR

    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "resnet18_best.pth"

    best_val_loss = float("inf")

    # ------------------------------------------
    # PHASE 1: Train classifier only
    # ------------------------------------------

    print("\nPHASE 1: Training classifier")

    optimizer = Adam(
        model.model.fc.parameters(),
        lr=0.001
    )

    for epoch in range(3):

        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer
        )

        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        print(f"\nPhase 1 - Epoch {epoch + 1}/3")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_acc:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_acc:.2f}%")

        history.append({
            "phase": "frozen",
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save({
                "model_state_dict": model.state_dict(),
                "num_classes": num_classes,
                "class_names": class_names,
                "phase": "frozen"
            }, checkpoint_path)

            print("Best model saved!")

    # ------------------------------------------
    # PHASE 2: Fine-tune layer4 and classifier
    # ------------------------------------------

    print("\nPHASE 2: Fine-tuning ResNet18")

    model.unfreeze_layer4()

    optimizer = Adam([
        {
            "params": model.model.layer4.parameters(),
            "lr": 0.00001
        },
        {
            "params": model.model.fc.parameters(),
            "lr": 0.0001
        }
    ])

    for epoch in range(2):

        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer
        )

        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        print(f"\nPhase 2 - Epoch {epoch + 1}/2")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_acc:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_acc:.2f}%")

        history.append({
            "phase": "fine_tuning",
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save({
                "model_state_dict": model.state_dict(),
                "num_classes": num_classes,
                "class_names": class_names,
                "phase": "fine_tuning"
            }, checkpoint_path)

            print("Best model saved!")

    # Save training history
    history_path = results_dir / "resnet18_training_history.csv"

    with open(history_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "phase",
                "epoch",
                "train_loss",
                "train_accuracy",
                "val_loss",
                "val_accuracy"
            ]
        )

        writer.writeheader()
        writer.writerows(history)

    print("\nResNet18 training completed!")
    print("Best validation loss:", best_val_loss)
    print("Model saved at:", checkpoint_path)
    print("History saved at:", history_path)

    print("\nThe test loader has NOT been used.")
    print("We will evaluate the test set separately.")


if __name__ == "__main__":
    main()
