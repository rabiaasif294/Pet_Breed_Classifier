
import sys
from pathlib import Path

import torch
from PIL import Image

from src.Config import Config
from src.dataset import get_dataloaders, get_eval_transform
from src.model import PetCNN


def predict_image(image_path):

    device = Config.get_device()
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not Config.MODEL_PATH.exists():
        raise FileNotFoundError("Trained model checkpoint not found.")

    # Load checkpoint
    checkpoint = torch.load(
        Config.MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    # Get class names from checkpoint if available.
    # Otherwise, retrieve them from the dataset.
    if "class_names" in checkpoint and "num_classes" in checkpoint:
        class_names = checkpoint["class_names"]
        num_classes = checkpoint["num_classes"]
    else:
        print("Class names missing from checkpoint. Loading dataset labels...")

        _, _, _, class_names, num_classes = get_dataloaders()

    # Initialize model
    model = PetCNN(num_classes=num_classes).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Prepare image
    transform = get_eval_transform()

    image = Image.open(image_path).convert(Config.IMAGE_FORMAT)
    image_tensor = transform(image).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        top_probabilities, top_indices = torch.topk(
            probabilities,
            k=min(Config.TOP_K_PREDICTIONS, num_classes),
            dim=1
        )

    results = []

    for probability, index in zip(
        top_probabilities[0],
        top_indices[0]
    ):
        breed = class_names[index.item()]
        confidence = probability.item() * 100

        results.append({
            "breed": breed,
            "confidence": confidence
        })

    return results


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print('Example: python -m src.predict "data/test_pet.PNG"')
    else:
        predictions = predict_image(sys.argv[1])

        print("\nPrediction Results")
        print("------------------")

        for result in predictions:
            print(
                f"{result['breed']}: "
                f"{result['confidence']:.2f}%"
            )
