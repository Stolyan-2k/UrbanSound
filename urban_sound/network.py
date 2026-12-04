import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from urban_sound.audio import CLASSES


class SpectrogramResNet(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, len(CLASSES))

    def forward(self, features):
        return self.backbone(features.repeat(1, 3, 1, 1))


def make_network(name, pretrained=False):
    if name == "resnet18":
        return SpectrogramResNet(pretrained)
    if name != "baseline":
        raise ValueError(f"Unknown model: {name}")
    layers = []
    input_channels = 1
    for channels in (16, 32, 64):
        layers.extend(
            [
                nn.Conv2d(input_channels, channels, 3, padding=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
        )
        input_channels = channels
    return nn.Sequential(
        *layers,
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(input_channels, len(CLASSES)),
    )


class Probabilities(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features):
        return torch.softmax(self.model(features), dim=1)
