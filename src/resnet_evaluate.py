
import csv
import json
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

from src.Config import Config
from src.dataset import get_dataloaders
from src.resnet_model import PetResNet


def evaluate_resnet():

    device = Config.get_device()

    print("Using device:", device)

    # Load the same dataset splits
    (
        train_loader,
        val_loader,
        test_loader,
        class_names,
        num_classes
    ) = get_dataloaders()

    print("Test images:", len(test_loader.dataset))

    # Load saved ResNet checkpoint
    checkpoint_path = Config.OUTPUT_DIR / "resnet18_best.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    # Verify class ordering
    if checkpoint["class_names"] != class_names:
        raise ValueError(
            "Dataset class ordering does not match checkpoint."
        )

    # Rebuild model and load weights
    model = PetResNet(
        num_classes=num_classes,
        pretrained=False
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Best checkpoint loaded.")
    print("Best checkpoint phase:", checkpoint["phase"])

    all_predictions = []
    all_labels = []

    # Evaluate only on test data
    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(labels.tolist())

    # Calculate overall metrics
    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=Config.ZERO_DIVISION
        )
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            average="weighted",
            zero_division=Config.ZERO_DIVISION
        )
    )

    print("\n========== RESNET18 TEST RESULTS ==========")

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall: {macro_recall:.4f}")
    print(f"Macro F1-Score: {macro_f1:.4f}")
    print(f"Weighted Precision: {weighted_precision:.4f}")
    print(f"Weighted Recall: {weighted_recall:.4f}")
    print(f"Weighted F1-Score: {weighted_f1:.4f}")

    # Classification report
    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=Config.ZERO_DIVISION,
        output_dict=True
    )

    results_dir = Config.RESULTS_DIR / "resnet18_evaluation"
    results_dir.mkdir(parents=True, exist_ok=True)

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

    cm_path = results_dir / "confusion_matrix.csv"

    with open(cm_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["Actual / Predicted"] + class_names)

        for class_name, row in zip(class_names, cm):

            writer.writerow([class_name] + row.tolist())

    # Save confusion matrix image
    plt.figure(figsize=Config.CONFUSION_MATRIX_FIGSIZE)

    plt.imshow(cm, interpolation="nearest")

    plt.title("ResNet18 Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.colorbar()

    plt.xticks(range(num_classes), class_names, rotation=90)
    plt.yticks(range(num_classes), class_names)

    plt.tight_layout()

    cm_image_path = results_dir / "confusion_matrix.png"

    plt.savefig(cm_image_path, dpi=Config.PLOT_DPI)
    plt.close()

    # Save overall metrics
    metrics = {
        "model": "ResNet18",
        "checkpoint_phase": checkpoint["phase"],
        "test_images": len(all_labels),
        "num_classes": num_classes,
        "accuracy": accuracy,
        "accuracy_percent": accuracy * 100,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1
    }

    metrics_path = results_dir / "test_metrics.json"

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nEvaluation completed!")
    print("Results folder:", results_dir)
    print("Classification report:", report_path)
    print("Confusion matrix:", cm_path)
    print("Confusion matrix image:", cm_image_path)
    print("Metrics JSON:", metrics_path)


if __name__ == "__main__":
    evaluate_resnet()
