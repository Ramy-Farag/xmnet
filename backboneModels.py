"""Backbones and spatial attention for the XMNet experiments."""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from unet3 import UNet3PlusDecoderLayerModule, UNetDecoderLayerModule, get_segmentation

# End indices (exclusive) and channel counts at strides 2, 4, 8, 16 and 32.
# Reuse the classifier's existing modules when constructing the decoder skips.
STAGES = {
    "densenet161": ((3, 5, 7, 9, 12), (96, 384, 768, 2112, 2208)),
    "densenet121": ((3, 5, 7, 9, 12), (64, 256, 512, 1024, 1024)),
    "resnet18": ((3, 5, 6, 7, 8), (64, 64, 128, 256, 512)),
    "resnet34": ((3, 5, 6, 7, 8), (64, 64, 128, 256, 512)),
    "resnet50": ((3, 5, 6, 7, 8), (64, 256, 512, 1024, 2048)),
    "mobilenet_v2": ((2, 4, 7, 14, 19), (16, 24, 32, 96, 1280)),
}


def set_encoder_layers(features, backbone):
    ends, channels = STAGES[backbone]
    blocks = list(features.children())
    if len(blocks) != ends[-1]:
        raise ValueError(f"Unexpected torchvision layer layout for {backbone}")
    stages = nn.ModuleDict()
    start = 0
    for stage, end in enumerate(ends, 1):
        stages[str(stage)] = nn.Sequential(*blocks[start:end])
        start = end
    return stages, channels


class XMNET(nn.Module):
    def __init__(
        self,
        backbone_name,
        num_classes,
        MANet=False,
        XMNET=True,
        mask_guided=False,
        seg_included=None,
        freeze_all=False,
        no_sig_classes=1,
        Unet=True,
        meanfrom=3,
        pretrained=True,
    ):
        super().__init__()

        self.MANet = MANet
        self.XMNET = XMNET
        self.backbone_name = backbone_name
        self.mask_guided = mask_guided

        self.Unet = Unet
        self.seg_included = seg_included
        self.no_classes = no_sig_classes
        self.freeze_all = freeze_all

        self.meanfrom = meanfrom

        if backbone_name not in STAGES:
            raise ValueError(f"Unsupported backbone {backbone_name}")
        if mask_guided and not (MANet or XMNET):
            raise ValueError("Mask guidance requires an attention module.")
        if backbone_name.startswith("densenet"):
            self.features = DensenetEncoder(backbone_name, num_classes, pretrained)
            freeze_before = 9
        elif backbone_name.startswith("resnet"):
            self.features = ResNetEncoder(backbone_name, num_classes, pretrained)
            freeze_before = 7
        else:
            self.features = MobileNet(backbone_name, num_classes, pretrained)
            freeze_before = 11
        self.classifier = self.features.classifier
        self.attention = nn.Conv2d(2, 1, kernel_size=1, bias=False)
        self._freeze_layers(self.features.features, freeze_before)

        if self.seg_included:
            self.Encoders, no_outputs_ch = set_encoder_layers(
                self.features.features, backbone_name
            )
            shape = no_outputs_ch[-1]
            self.center = nn.Conv2d(shape, shape, kernel_size=3, padding=1)
            decoder = (
                UNetDecoderLayerModule if self.Unet else UNet3PlusDecoderLayerModule
            )
            self.decoder_layers = nn.ModuleDict(
                {
                    str(i): decoder(
                        lvl=i, no_channels=no_outputs_ch, no_classes=self.no_classes
                    )
                    for i in range(1, 6)
                }
            )
            self.atten_layers = nn.ModuleDict(
                {
                    str(i): nn.Conv2d(2, 1, kernel_size=1, bias=False)
                    for i in range(1, 6)
                }
            )

    def _freeze_layers(self, model, upto):
        for index, child in enumerate(model.children(), 1):
            if index < upto:
                child.requires_grad_(False)
        if self.freeze_all:
            self.features.requires_grad_(False)
            self.attention.requires_grad_(False)
            self.classifier.requires_grad_(False)

    def getAttFeats(self, att_map, features):
        features = 0.5 * features + 0.5 * (att_map * features)
        return features

    def forward(self, x, mask=None):

        features = self.features(x)

        outputs = {}

        if self.MANet:
            fg_att = torch.mean(features, dim=1).unsqueeze(1)
            fg_att = torch.sigmoid(fg_att)
            features = self.getAttFeats(fg_att, features)

        elif self.XMNET:
            fg_att = self.attention(
                torch.cat(
                    (
                        torch.mean(features, dim=1).unsqueeze(1),
                        torch.max(features, dim=1)[0].unsqueeze(1),
                    ),
                    dim=1,
                )
            )
            fg_att = torch.sigmoid(fg_att)
            features = self.getAttFeats(fg_att, features)

        if self.backbone_name.startswith("densenet"):
            features = F.relu(features, inplace=True)

        out = F.adaptive_avg_pool2d(features, (1, 1))
        out = torch.flatten(out, 1)
        pooled_features = out
        out = self.classifier(out)

        outputs["out"] = out

        if self.mask_guided and mask is not None:
            h, w = fg_att.shape[2], fg_att.shape[3]
            mask = F.adaptive_avg_pool2d(mask, (h, w))
            fg_att = fg_att.view(fg_att.shape[0], -1)
            mask = mask.view(mask.shape[0], -1)

            mask = mask + 1e-12
            max_elmts = torch.max(mask, dim=1)[0].unsqueeze(1)
            mask = mask / max_elmts

            outputs["mask"] = mask
            outputs["fg_att"] = fg_att

        if self.seg_included:
            Encoder_outputs = self.get_encoder_ops(x, self.meanfrom)
            Encoder_5 = Encoder_outputs[4]
            Conv_Encoder_5 = self.center(Encoder_5)
            decoded = get_segmentation(
                self.decoder_layers, Encoder_outputs, Conv_Encoder_5
            )
            outputs["Final_seg"] = decoded[0]
            for i, layer in enumerate(decoded[1:], 2):
                outputs[f"decoder_layer_{i}"] = layer.mean(dim=1, keepdim=True)
        return outputs, pooled_features

    def get_encoder_ops(self, x, meanfrom=3):
        skips = []
        for i in range(1, 6):
            x = self.Encoders[str(i)](x)
            if i < meanfrom:
                skips.append(x)
            else:
                summary = torch.cat(
                    [x.mean(1, keepdim=True), x.max(1, keepdim=True).values], dim=1
                )
                weights = torch.sigmoid(self.atten_layers[str(i)](summary))
                skips.append(self.getAttFeats(weights, x))
        return skips


class DensenetEncoder(nn.Module):
    def __init__(self, backbone_name, num_classes, pretrained=True):
        super().__init__()
        net = models.get_model(backbone_name, weights="DEFAULT" if pretrained else None)
        self.features = net.features
        self.classifier = nn.Linear(net.classifier.in_features, num_classes)

    def forward(self, x):
        return self.features(x)


class ResNetEncoder(nn.Module):
    def __init__(self, backbone_name, num_classes, pretrained=True):
        super().__init__()
        net = models.get_model(backbone_name, weights="DEFAULT" if pretrained else None)
        self.features = nn.Sequential(*list(net.children())[:-2])
        self.classifier = nn.Linear(net.fc.in_features, num_classes)

    def forward(self, x):
        return self.features(x)


class MobileNet(nn.Module):
    def __init__(self, backbone_name, num_classes, pretrained=True):
        super().__init__()
        net = models.get_model(backbone_name, weights="DEFAULT" if pretrained else None)
        self.features = net.features
        self.classifier = nn.Sequential(
            nn.Dropout(0.2), nn.Linear(net.last_channel, num_classes)
        )

    def forward(self, x):
        return self.features(x)
