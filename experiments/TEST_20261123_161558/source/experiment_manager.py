
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

import torch
import torchvision

from src.Config import Config


class ExperimentManager:

    def __init__(self, model_name=None):

        self.model_name = model_name or Config.MODEL_NAME

        # Create a unique experiment folder
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        base_name = f"{self.model_name}_{timestamp}"

        self.experiments_root = Config.PROJECT_ROOT / "experiments"
        self.run_dir = self.experiments_root / base_name

        counter = 1

        while self.run_dir.exists():
            self.run_dir = self.experiments_root / f"{base_name}_{counter:02d}"
            counter += 1

        # Create experiment directories
        self.run_dir.mkdir(parents=True)

        self.source_dir = self.run_dir / "source"
        self.graphs_dir = self.run_dir / "graphs"

        self.source_dir.mkdir()
        self.graphs_dir.mkdir()

        self.best_model_path = self.run_dir / "best_model.pth"
        self.last_model_path = self.run_dir / "last_model.pth"
        self.history_path = self.run_dir / "training_history.csv"

        print("\nExperiment created:", self.run_dir)

    def save_config(self, class_names, num_classes):

        config_data = {}

        for key, value in vars(Config).items():

            if key.isupper():

                if isinstance(value, Path):
                    value = str(value)

                config_data[key] = value

        config_data["EXPERIMENT_NAME"] = self.run_dir.name
        config_data["NUM_CLASSES"] = num_classes
        config_data["CLASS_NAMES"] = class_names
        config_data["PYTHON_VERSION"] = __import__("sys").version
        config_data["PYTORCH_VERSION"] = torch.__version__
        config_data["TORCHVISION_VERSION"] = torchvision.__version__

        with open(self.run_dir / "config.json", "w") as file:
            json.dump(config_data, file, indent=4)

    def save_architecture(self, model, class_names):

        architecture = (
            f"EXPERIMENT: {self.run_dir.name}\n\n"
            f"MODEL NAME: {self.model_name}\n\n"
            f"{model}\n\n"
            f"NUMBER OF CLASSES: {len(class_names)}\n"
            f"CLASS NAMES: {class_names}\n"
        )

        with open(self.run_dir / "architecture.txt", "w") as file:
            file.write(architecture)

    def save_source(self):

        source_files = [
            "Config.py",
            "train.py",
            "model.py",
            "dataset.py",
            "evaluate.py",
            "predict.py",
            "app.py",
            "experiment_manager.py"
        ]

        for filename in source_files:

            source_path = Config.SRC_DIR / filename

            if source_path.exists():
                shutil.copy2(source_path, self.source_dir / filename)

    def save_experiment_info(self, train_count, val_count, test_count, device):

        info = {
            "experiment_name": self.run_dir.name,
            "created_at": datetime.now().isoformat(),
            "model_name": self.model_name,
            "device": str(device),
            "training_images": train_count,
            "validation_images": val_count,
            "test_images": test_count
        }

        with open(self.run_dir / "experiment_info.json", "w") as file:
            json.dump(info, file, indent=4)

    def save_checkpoint(
        self,
        model,
        optimizer,
        epoch,
        history,
        val_loss,
        val_accuracy,
        class_names,
        num_classes,
        is_best=False
    ):

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "class_names": class_names,
            "num_classes": num_classes,
            "history": history
        }

        # Save latest completed epoch
        torch.save(checkpoint, self.last_model_path)

        # Save best validation model separately
        if is_best:
            torch.save(checkpoint, self.best_model_path)

    def save_history(self, history):

        if not history:
            return

        with open(self.history_path, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=history[0].keys()
            )

            writer.writeheader()
            writer.writerows(history)

    def save_graphs(self, history):

        import matplotlib.pyplot as plt

        epochs = [item["epoch"] for item in history]

        train_losses = [item["train_loss"] for item in history]
        val_losses = [item["val_loss"] for item in history]

        train_acc = [item["train_accuracy"] for item in history]
        val_acc = [item["val_accuracy"] for item in history]

        # Loss graph
        plt.figure(figsize=Config.TRAINING_FIGSIZE)

        plt.plot(epochs, train_losses, marker="o", label="Training Loss")
        plt.plot(epochs, val_losses, marker="o", label="Validation Loss")

        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training and Validation Loss")
        plt.legend()
        plt.grid(True)

        plt.savefig(
            self.graphs_dir / "loss_curve.png",
            dpi=Config.PLOT_DPI
        )

        plt.close()

        # Accuracy graph
        plt.figure(figsize=Config.TRAINING_FIGSIZE)

        plt.plot(epochs, train_acc, marker="o", label="Training Accuracy")
        plt.plot(epochs, val_acc, marker="o", label="Validation Accuracy")

        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Training and Validation Accuracy")
        plt.legend()
        plt.grid(True)

        plt.savefig(
            self.graphs_dir / "accuracy_curve.png",
            dpi=Config.PLOT_DPI
        )

        plt.close()
