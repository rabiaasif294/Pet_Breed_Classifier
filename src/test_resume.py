
import torch
import torch.nn as nn
import torch.optim as optim

from src.experiment_manager import ExperimentManager


# Create a small dummy model
model = nn.Linear(3, 2)

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# Create a new test experiment
experiment = ExperimentManager(model_name="RESUME_TEST")

class_names = ["Cat", "Dog"]

# Sample training history
history = [
    {
        "epoch": 1,
        "train_loss": 0.8,
        "train_accuracy": 0.70,
        "val_loss": 0.7,
        "val_accuracy": 0.75
    },
    {
        "epoch": 2,
        "train_loss": 0.6,
        "train_accuracy": 0.80,
        "val_loss": 0.5,
        "val_accuracy": 0.85
    }
]

# Save checkpoint
experiment.save_checkpoint(
    model=model,
    optimizer=optimizer,
    epoch=2,
    history=history,
    val_loss=0.5,
    val_accuracy=0.85,
    class_names=class_names,
    num_classes=2,
    is_best=True
)

# Create a fresh model and optimizer
new_model = nn.Linear(3, 2)

new_optimizer = optim.Adam(
    new_model.parameters(),
    lr=0.001
)

# Reopen the same experiment
resumed_experiment = ExperimentManager(
    model_name="RESUME_TEST",
    resume_dir=experiment.run_dir
)

# Restore checkpoint
start_epoch, loaded_history, best_loss = (
    resumed_experiment.load_checkpoint(
        new_model,
        new_optimizer,
        torch.device("cpu")
    )
)

# Verify restored information
assert start_epoch == 2
assert len(loaded_history) == 2
assert best_loss == 0.5

# Verify model weights
for old_param, new_param in zip(
    model.parameters(),
    new_model.parameters()
):
    assert torch.equal(old_param, new_param)

print("\nALL RESUME TESTS PASSED!")
print("Last completed epoch:", start_epoch)
print("Next epoch:", start_epoch + 1)
print("Best validation loss:", best_loss)
print("Experiment folder:", resumed_experiment.run_dir)
