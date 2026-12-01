
import torch
import torch.nn as nn
import torch.optim as optim

from src.experiment_manager import ExperimentManager

# Create a tiny dummy model
model = nn.Linear(3, 2)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Create experiment
experiment = ExperimentManager(model_name="TEST")

class_names = ["Cat", "Dog"]

# Test documentation
experiment.save_config(class_names, 2)
experiment.save_architecture(model, class_names)
experiment.save_source()

experiment.save_experiment_info(
    train_count=10,
    val_count=4,
    test_count=4,
    device="cpu"
)

# Sample training history
history = [
    {
        "epoch": 1,
        "train_loss": 0.8,
        "train_accuracy": 0.70,
        "val_loss": 0.7,
        "val_accuracy": 0.75
    }
]

# Test checkpoint saving
experiment.save_checkpoint(
    model=model,
    optimizer=optimizer,
    epoch=1,
    history=history,
    val_loss=0.7,
    val_accuracy=0.75,
    class_names=class_names,
    num_classes=2,
    is_best=True
)

# Test CSV and graph saving
experiment.save_history(history)
experiment.save_graphs(history)

print("\nALL EXPERIMENT SAVING TESTS PASSED!")
print("Saved at:", experiment.run_dir)
