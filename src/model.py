
import torch.nn as nn

from src.Config import Config


class PetCNN(nn.Module):

    def __init__(self, num_classes=None):

        super(PetCNN, self).__init__()

        if num_classes is None:
            num_classes = Config.NUM_CLASSES_OVERRIDE

        if num_classes is None:
            raise ValueError(
                "Pass the detected number of classes to PetCNN."
            )

        channels = Config.CONV_CHANNELS

        # Feature extraction blocks
        self.features = nn.Sequential(

            # Block 1: 3 -> 32
            nn.Conv2d(
                Config.IMAGE_CHANNELS,
                channels[0],
                kernel_size=Config.KERNEL_SIZE,
                padding=Config.PADDING
            ),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(Config.POOL_SIZE),

            # Block 2: 32 -> 64
            nn.Conv2d(
                channels[0],
                channels[1],
                kernel_size=Config.KERNEL_SIZE,
                padding=Config.PADDING
            ),
            nn.BatchNorm2d(channels[1]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(Config.POOL_SIZE),

            # Block 3: 64 -> 128
            nn.Conv2d(
                channels[1],
                channels[2],
                kernel_size=Config.KERNEL_SIZE,
                padding=Config.PADDING
            ),
            nn.BatchNorm2d(channels[2]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(Config.POOL_SIZE),

            # Block 4: 128 -> 256
            nn.Conv2d(
                channels[2],
                channels[3],
                kernel_size=Config.KERNEL_SIZE,
                padding=Config.PADDING
            ),
            nn.BatchNorm2d(channels[3]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(Config.POOL_SIZE)

        )

        # Reduce feature maps to 1x1
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classification layers
        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                channels[-1],
                Config.FC_HIDDEN_SIZE
            ),

            nn.ReLU(inplace=True),

            nn.Dropout(Config.DROPOUT_RATE),

            nn.Linear(
                Config.FC_HIDDEN_SIZE,
                num_classes
            )

        )

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = self.classifier(x)

        return x
