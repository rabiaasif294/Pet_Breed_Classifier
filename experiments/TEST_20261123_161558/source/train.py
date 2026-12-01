
import torch
import torch.nn as nn
import torch.optim as optim

from src.Config import Config
from src.dataset import get_dataloaders
from src.model import PetCNN
from src.experiment_manager import ExperimentManager


# ==========================================
# TRAIN ONE EPOCH
# ==========================================

def train_one_epoch(model, loader, criterion, optimizer, device):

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

    return total_loss / total, correct / total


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

    return total_loss / total, correct / total


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def main():

    # Set random seed
    torch.manual_seed(Config.RANDOM_SEED)

    # Select device
    device = Config.get_device()

    print("\nUsing device:", device)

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

    # Create experiment
    experiment = ExperimentManager()

    # Save experiment documentation
    experiment.save_config(class_names, num_classes)

    experiment.save_architecture(model, class_names)

    experiment.save_source()

    experiment.save_experiment_info(
        len(train_loader.dataset),
        len(val_loader.dataset),
        len(test_loader.dataset),
        device
    )

    history = []

    best_val_loss = float("inf")

    print("\nStarting model training...")
    print("Experiment folder:", experiment.run_dir)

    # ======================================
    # TRAINING LOOP
    # ======================================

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

        print(f"\nEpoch [{epoch + 1}/{Config.EPOCHS}]")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_accuracy * 100:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")

        # Check whether this is the best model
        is_best = val_loss < best_val_loss

        if is_best:
            best_val_loss = val_loss

        # Save checkpoints after EVERY epoch
        experiment.save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch + 1,
            history=history,
            val_loss=val_loss,
            val_accuracy=val_accuracy,
            class_names=class_names,
            num_classes=num_classes,
            is_best=is_best
        )

        # Save history and graphs after EVERY epoch
        experiment.save_history(history)
        experiment.save_graphs(history)

        if is_best:
            print("Best model saved!")

        print("Experiment progress saved.")

    print("\nTraining completed!")

    print("Best validation loss:", round(best_val_loss, 4))

    print("Experiment saved at:", experiment.run_dir)


if __name__ == "__main__":
    main()
