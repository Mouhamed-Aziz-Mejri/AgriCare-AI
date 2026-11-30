"""Day 4-5: CNN baseline and ResNet18 transfer learning."""
import torch.nn as nn
from torchvision import models


class SimpleCNN(nn.Module):
    """Baseline CNN trained from scratch: 4 conv blocks -> global pool -> classifier."""

    def __init__(self, num_classes: int, dropout: float = 0.4):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_resnet18(num_classes: int, pretrained: bool = True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    m = models.resnet18(weights=weights)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
    return m


def build_mobilenet_v3_small(num_classes: int, pretrained: bool = True):
    """Lightweight pretrained CNN (same layout as the Colab notebook)."""
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    m = models.mobilenet_v3_small(weights=weights)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    return m


def build_model(name: str, num_classes: int, pretrained: bool = True):
    if name == "cnn":
        return SimpleCNN(num_classes)
    if name == "resnet18":
        return build_resnet18(num_classes, pretrained)
    if name == "mobilenet_v3_small":
        return build_mobilenet_v3_small(num_classes, pretrained)
    raise ValueError(f"Unknown model: {name}")


def set_trainable(model: nn.Module, prefixes):
    """Freeze everything, then unfreeze parameters whose name starts with one of `prefixes`.
    prefixes=None -> everything trainable."""
    for name, p in model.named_parameters():
        p.requires_grad = prefixes is None or any(name.startswith(x) for x in prefixes)


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
