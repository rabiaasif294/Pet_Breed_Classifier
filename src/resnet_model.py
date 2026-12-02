
import torch
import torch.nn as nn
from torchvision import models


class PetResNet(nn.Module):

    def __init__(self, num_classes=37, pretrained=True):

        super().__init__()

        # Load pretrained ResNet18
        if pretrained:
            weights = models.ResNet18_Weights.DEFAULT
        else:
            weights = None

        self.model = models.resnet18(weights=weights)

        # Freeze all pretrained layers initially
        for param in self.model.parameters():
            param.requires_grad = False

        # Replace the original classifier
        in_features = self.model.fc.in_features

        self.model.fc = nn.Linear(
            in_features,
            num_classes
        )

    def unfreeze_layer4(self):

        # Allow the final ResNet block to learn
        for param in self.model.layer4.parameters():
            param.requires_grad = True

    def forward(self, x):

        return self.model(x)
