import torch
from torch import nn


class UNet3PlusDecoderLayerModule(nn.Module):
    def __init__(self, lvl, no_channels, no_classes):
        super().__init__()
        self.layers = nn.ModuleDict()
        self.decoder_layer_1 = lvl == 1
        for i in range(1, 6):
            SF = self.determine_updo_scaling(i, lvl)
            in_channels = no_channels[i - 1]
            if i == lvl + 1:
                self.layers[str(i)] = self.conv_block(
                    in_channels=no_classes, out_channels=64, SF=SF
                )
            else:
                self.layers[str(i)] = self.conv_block(
                    in_channels=in_channels, out_channels=64, SF=SF
                )

        self.layers[str(6)] = self.conv_block(
            in_channels=320, out_channels=no_classes, SF=1, Final=True
        )

    def conv_block(self, in_channels, out_channels, SF, Final=False):
        if SF > 1:
            SF = int(SF)
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.Upsample(scale_factor=SF, mode="bilinear", align_corners=True),
            )
        elif SF < 1:
            stride = int(SF**-1)
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.MaxPool2d(3, stride=stride, padding=1),
            )

        else:
            if Final and not (self.decoder_layer_1):
                return nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
            else:
                return nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def determine_updo_scaling(self, From, To):
        return 2 ** (From - To)

    def forward(self, Enc_outputs, next_decoder_layer_output, lvl):

        if next_decoder_layer_output is None:
            outputs = [self.layers[str(i)](Enc_outputs[i - 1]) for i in range(1, 6)]

        else:
            outputs = [
                self.layers[str(i)](next_decoder_layer_output)
                if i == lvl + 1
                else self.layers[str(i)](Enc_outputs[i - 1])
                for i in range(1, 6)
            ]

        concatenated_output = torch.cat(outputs, dim=1)
        final_output = self.layers[str(6)](concatenated_output)

        return final_output


def get_segmentation(decoder_layers, Encoder_outputs, Conv_Encoder_5):
    """Return the final mask logits followed by decoder levels 2 through 5."""
    x = Conv_Encoder_5
    outputs = []
    for level in range(5, 0, -1):
        x = decoder_layers[str(level)](Encoder_outputs, x, level)
        outputs.append(x)
    return tuple(reversed(outputs))


class UNetDecoderLayerModule(nn.Module):
    def __init__(self, lvl, no_channels, no_classes=1):
        super().__init__()
        self.layers = nn.ModuleDict()
        in_channels = no_channels[lvl - 1] * 2
        if lvl == 1:
            out_channels = no_channels[lvl - 1]
        else:
            out_channels = no_channels[lvl - 2]

        if lvl != 1:
            self.layers[str(1)] = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    padding=1,
                ),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    out_channels, out_channels=out_channels, kernel_size=3, padding=1
                ),
                nn.ReLU(inplace=True),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            )
        else:
            self.layers[str(1)] = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    padding=1,
                ),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    out_channels, out_channels=out_channels, kernel_size=3, padding=1
                ),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    out_channels, out_channels=no_classes, kernel_size=3, padding=1
                ),
            )

    def forward(self, Enc_outputs, next_decoder_layer_output, lvl):
        concat = torch.cat([Enc_outputs[lvl - 1], next_decoder_layer_output], 1)
        out = self.layers[str(1)](concat)
        return out
