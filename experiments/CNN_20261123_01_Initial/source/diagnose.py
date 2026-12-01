
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Subset, DataLoader

from src.dataset import get_dataloaders
from src.model import PetCNN
from src import Config

# Use CPU/GPU configured for the project
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Load dataset
train_loader, _, _, class_names, num_classes = get_dataloaders()

# Select 32 fixed training images
dataset = train_loader.dataset
indices = list(range(32))

# Disable random augmentation for this diagnostic
dataset.dataset.transform = None

# Build a fixed dataset using evaluation transforms
from src.dataset import get_eval_transform

dataset.dataset.transform = get_eval_transform()
small_dataset = Subset(dataset, indices)

loader = DataLoader(
    small_dataset,
    batch_size=32,
    shuffle=True
)

# Create a fresh model
model = PetCNN(num_classes=num_classes).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.003)

# Train repeatedly on the same 32 images
for step in range(1, 201):
    model.train()

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=1)
        accuracy = (predictions == labels).float().mean().item() * 100

    if step % 20 == 0:
        print(
            f"Step [{step}/200] "
            f"Loss: {loss.item():.4f} "
            f"Accuracy: {accuracy:.2f}%"
        )

print("\nDiagnostic completed.")
