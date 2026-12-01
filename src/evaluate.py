
import argparse
import csv
import json
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.Config import Config
from src.dataset import get_dataloaders
from src.model import PetCNN


def evaluate_model(experiment_dir):

    experiment_dir = Path(experiment_dir)

    checkpoint_path = experiment_dir / "best_model.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Best checkpoint not found: {checkpoint_path}"
        )

    # Create a separate evaluation folder
    results_dir = experiment_dir / "evaluation"
    results_dir.mkdir(parents=True, exist_ok=True)

    device = Config.get_device()

    print("Using device:", device)
    print("Experiment:", experiment_dir.name)

    # Load dataset
    (
        train_loader,
        val_loader,
        test_loader,
        class_names,
        num_classes
    ) = get_dataloaders()

    print("Test images:", len(test_loader.dataset))

    # Load model
    model = PetCNN(num_classes=num_classes).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    saved_class_names = checkpoint.get("class_names")

    if saved_class_names != class_names:
        raise ValueError(
            "Dataset class ordering does not match the checkpoint."
        )

    model.eval()

    print("Best checkpoint loaded.")
    print("Checkpoint epoch:", checkpoint["epoch"])

    all_predictions = []
    all_labels = []

    # Evaluate on test dataset
    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    # Calculate accuracy
    accuracy = accuracy_score(all_labels, all_predictions)

    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

    # Classification report
    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=Config.ZERO_DIVISION,
        output_dict=True
    )

    report_path = results_dir / "classification_report.csv"

    with open(report_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Class",
            "Precision",
            "Recall",
            "F1-Score",
            "Support"
        ])

        for class_name, values in report.items():

            if isinstance(values, dict):

                writer.writerow([
                    class_name,
                    values["precision"],
                    values["recall"],
                    values["f1-score"],
                    values["support"]
                ])

    # Confusion matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(num_classes))
    )

    # Save confusion matrix CSV
    cm_path = results_dir / "confusion_matrix.csv"

    with open(cm_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["Actual / Predicted"] + class_names)

        for class_name, row in zip(class_names, cm):

            writer.writerow([class_name] + row.tolist())

    # Save confusion matrix image
    plt.figure(figsize=Config.CONFUSION_MATRIX_FIGSIZE)

    plt.imshow(cm, interpolation="nearest")

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.colorbar()

    plt.xticks(range(num_classes), class_names, rotation=90)
    plt.yticks(range(num_classes), class_names)

    plt.tight_layout()

    cm_image_path = results_dir / "confusion_matrix.png"

    plt.savefig(cm_image_path, dpi=Config.PLOT_DPI)
    plt.close()

    # Save accuracy
    accuracy_path = results_dir / "test_accuracy.txt"

    with open(accuracy_path, "w") as file:

        file.write(f"Test Accuracy: {accuracy * 100:.2f}%\n")
        file.write(f"Test Images: {len(all_labels)}\n")
        file.write(f"Checkpoint Epoch: {checkpoint['epoch']}\n")

    # Save machine-readable metrics
    metrics = {
        "experiment_name": experiment_dir.name,
        "test_accuracy": accuracy,
        "test_accuracy_percent": accuracy * 100,
        "test_images": len(all_labels),
        "checkpoint_epoch": checkpoint["epoch"],
        "num_classes": num_classes
    }

    metrics_path = results_dir / "test_metrics.json"

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nEvaluation completed!")

    print("Evaluation folder:", results_dir)
    print("Classification report:", report_path)
    print("Confusion matrix CSV:", cm_path)
    print("Confusion matrix image:", cm_image_path)
    print("Accuracy:", accuracy_path)
    print("Metrics JSON:", metrics_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate a saved experiment."
    )

    parser.add_argument(
        "experiment_dir",
        help="Path to the experiment folder"
    )

    args = parser.parse_args()

    evaluate_model(args.experiment_dir)
