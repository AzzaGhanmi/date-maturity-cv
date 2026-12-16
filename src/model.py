"""Model definitions.

- simple_cnn      : small CNN trained from scratch (baseline, no pre-training)
- efficientnet_b0 : EfficientNet-B0 pre-trained on ImageNet, fine-tuned
- mobilenet_v3    : MobileNetV3-Small pre-trained on ImageNet (light model)
"""

import torch.nn as nn
from torchvision import models

import config


class SimpleCNN(nn.Module):
    """4 convolution blocks + global average pooling + classifier.

    Each block: Conv 3x3 -> BatchNorm -> ReLU -> MaxPool (image size / 2).
    224 -> 112 -> 56 -> 28 -> 14, with 32 -> 64 -> 128 -> 256 filters.
    """

    def __init__(self, num_classes: int):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.3),
                                        nn.Linear(256, num_classes))

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def build_model(name: str, num_classes: int = len(config.CLASSES),
                pretrained: bool = True) -> nn.Module:
    """Create a model by name and replace its last layer by a 7-class layer."""
    if name == "simple_cnn":
        return SimpleCNN(num_classes)

    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    if name == "mobilenet_v3":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unknown model: {name}")


def get_last_conv_layer(model: nn.Module) -> nn.Module:
    """Layer used by Grad-CAM: the last convolutional block.

    The three models all store their convolutional part in `model.features`.
    """
    return model.features[-1]
