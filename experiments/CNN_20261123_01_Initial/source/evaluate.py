
import csv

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


def evaluate_model():

    # Select device
    device = Config.get_device()

    print("Using device:", device)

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
    model = PetCNN(
        num_classes=num_classes
    ).to(device)

    if not Config.MODEL_PATH.exists():

        raise FileNotFoundError(
            "Trained model checkpoint not found."
        )

    checkpoint = torch.load(
        Config.MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Verify class ordering
    saved_class_names = checkpoint.get("class_names")

    if (
        saved_class_names is not None
        and saved_class_names != class_names
    ):

        raise ValueError(
            "Dataset class order does not match the "
            "trained model. Use the original dataset "
            "or train the model again."
        )

    model.eval()

    print("Best checkpoint loaded.")

    print("Checkpoint epoch:", checkpoint["epoch"])

    all_predictions = []

    all_labels = []

    # Test evaluation
    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.tolist()
            )

    # Accuracy
    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    print(
        "\nTest Accuracy:",
        round(accuracy * 100, 2),
        "%"
    )

    # Classification report
    report = classification_report(

        all_labels,

        all_predictions,

        labels=list(range(num_classes)),

        target_names=class_names,

        zero_division=Config.ZERO_DIVISION,

        output_dict=True

    )

    Config.RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        Config.CLASSIFICATION_REPORT_PATH,
        "w",
        newline=""
    ) as file:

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

    # Save confusion matrix plot
    plt.figure(
        figsize=Config.CONFUSION_MATRIX_FIGSIZE
    )

    plt.imshow(
        cm,
        interpolation="nearest"
    )

    plt.title("Confusion Matrix")

    plt.xlabel("Predicted Class")

    plt.ylabel("Actual Class")

    plt.colorbar()

    plt.xticks(
        range(num_classes),
        class_names,
        rotation=90
    )

    plt.yticks(
        range(num_classes),
        class_names
    )

    plt.tight_layout()

    plt.savefig(
        Config.CONFUSION_MATRIX_PATH,
        dpi=Config.PLOT_DPI
    )

    plt.close()

    # Save accuracy
    with open(
        Config.TEST_ACCURACY_PATH,
        "w"
    ) as file:

        file.write(
            f"Test Accuracy: {accuracy * 100:.2f}%\n"
        )

        file.write(
            f"Test Images: {len(all_labels)}\n"
        )

    print("\nEvaluation completed!")

    print(
        "Classification report:",
        Config.CLASSIFICATION_REPORT_PATH
    )

    print(
        "Confusion matrix:",
        Config.CONFUSION_MATRIX_PATH
    )

    print(
        "Accuracy:",
        Config.TEST_ACCURACY_PATH
    )


if __name__ == "__main__":

    evaluate_model()
