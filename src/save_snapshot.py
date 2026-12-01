
import json
import platform
from pathlib import Path

import torch
import torchvision

from src import Config
from src.model import PetCNN

# Existing experiment archive
RUN_DIR = Path("experiments/CNN_20261123_01_Initial")

# Load the saved improved CNN checkpoint
checkpoint_path = RUN_DIR / "outputs" / "best_model.pth"
checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

class_names = checkpoint["class_names"]
num_classes = len(class_names)

# Recreate the exact architecture definition
model = PetCNN(num_classes=num_classes)

# Save architecture
architecture_path = RUN_DIR / "architecture.txt"

with open(architecture_path, "w", encoding="utf-8") as file:
    file.write("EXPERIMENT: Initial Improved CNN\n\n")
    file.write(str(model))
    file.write("\n\n")
    file.write(f"Number of classes: {num_classes}\n")
    file.write(f"Class names: {class_names}\n")

# Collect configuration settings
config_data = {}

for key in dir(Config):
    if key.isupper():
        value = getattr(Config, key)

        if isinstance(value, Path):
            value = str(value)
        elif isinstance(value, (list, tuple)):
            value = list(value)
        elif not isinstance(value, (str, int, float, bool, type(None))):
            value = str(value)

        config_data[key] = value

# Add experiment and environment information
config_data["EXPERIMENT_NAME"] = "CNN_20261123_01_Initial"
config_data["NUM_CLASSES"] = num_classes
config_data["CLASS_NAMES"] = class_names
config_data["PYTHON_VERSION"] = platform.python_version()
config_data["PYTORCH_VERSION"] = torch.__version__
config_data["TORCHVISION_VERSION"] = torchvision.__version__

with open(
    RUN_DIR / "config.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(config_data, file, indent=4, default=str)

print("Snapshot created successfully!")
print("Architecture:", architecture_path)
print("Configuration:", RUN_DIR / "config.json")
