import torch
from torch import nn
from torchvision.models.segmentation import deeplabv3_resnet50, fcn_resnet50
from torchvision.models import resnet50, ResNet50_Weights, resnet34, ResNet34_Weights
from torchvision.ops import FeaturePyramidNetwork
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool


class DoubleConv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, n=1):
        super().__init__()
        self.d1 = DoubleConv(3, 32)
        self.d2 = DoubleConv(32, 64)
        self.d3 = DoubleConv(64, 128)
        self.d4 = DoubleConv(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.c3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.c2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.c1 = DoubleConv(64, 32)
        self.out = nn.Conv2d(32, n, 1)

    def forward(self, x):
        a = self.d1(x)
        b = self.d2(self.pool(a))
        c = self.d3(self.pool(b))
        d = self.d4(self.pool(c))
        z = self.c3(torch.cat([self.up3(d), c], 1))
        z = self.c2(torch.cat([self.up2(z), b], 1))
        z = self.c1(torch.cat([self.up1(z), a], 1))
        return self.out(z)


class ResNetFPN(nn.Module):
    def __init__(self, pretrained=True, n_classes=1):
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        backbone = resnet50(weights=weights)
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.fpn = FeaturePyramidNetwork(
            [256, 512, 1024, 2048], 256, extra_blocks=LastLevelMaxPool()
        )
        self.head = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(128, n_classes, 1),
        )

    def forward(self, x):
        size = x.shape[-2:]
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        p = self.fpn({"c2": c2, "c3": c3, "c4": c4, "c5": c5})
        z = self.head(p["c2"])
        return torch.nn.functional.interpolate(
            z, size=size, mode="bilinear", align_corners=False
        )


class UNetResNet34(nn.Module):
    """U-Net with an ImageNet-pretrained ResNet34 encoder.

    Complements the compact 4-level `unet` (~1.9 M parameters, trained from
    scratch), so that the effect of pretraining is separated from the
    architecture.
    """

    def __init__(self, pretrained=True, n_classes=1):
        super().__init__()
        enc = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)      # 1/2, 64
        self.pool = enc.maxpool
        self.e1, self.e2, self.e3, self.e4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4
        self.up4 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.d4 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.d3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.d2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 64, 2, 2)
        self.d1 = DoubleConv(128, 64)
        self.up0 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.out = nn.Conv2d(32, n_classes, 1)

    def forward(self, x):
        s0 = self.stem(x)               # 1/2
        s1 = self.e1(self.pool(s0))     # 1/4
        s2 = self.e2(s1)                # 1/8
        s3 = self.e3(s2)                # 1/16
        s4 = self.e4(s3)                # 1/32
        z = self.d4(torch.cat([self.up4(s4), s3], 1))
        z = self.d3(torch.cat([self.up3(z), s2], 1))
        z = self.d2(torch.cat([self.up2(z), s1], 1))
        z = self.d1(torch.cat([self.up1(z), s0], 1))
        return self.out(self.up0(z))


def build_model(name, pretrained=True):
    name = name.lower()
    if name == "unet":
        return UNet()
    if name == "unet_r34":
        return UNetResNet34(pretrained=pretrained)
    if name == "deeplabv3":
        # pretrained=True: COCO (VOC-label subset) weights from torchvision.
        # pretrained=False (only used to rebuild a model before loading a
        # checkpoint): no download of backbone weights.
        m = deeplabv3_resnet50(
            weights="DEFAULT" if pretrained else None,
            weights_backbone=None if not pretrained else "DEFAULT",
            aux_loss=True,
        )
        m.classifier[4] = nn.Conv2d(256, 1, 1)
        if m.aux_classifier:
            m.aux_classifier[4] = nn.Conv2d(256, 1, 1)
        return m
    if name == "fcn":
        m = fcn_resnet50(
            weights="DEFAULT" if pretrained else None,
            weights_backbone=None if not pretrained else "DEFAULT",
            aux_loss=True,
        )
        m.classifier[4] = nn.Conv2d(512, 1, 1)
        if m.aux_classifier:
            m.aux_classifier[4] = nn.Conv2d(256, 1, 1)
        return m
    if name == "fpn":
        return ResNetFPN(pretrained=pretrained)
    raise ValueError(f"Unsupported semantic model: {name}")


def logits_of(model, x):
    y = model(x)
    return y["out"] if isinstance(y, dict) else y
