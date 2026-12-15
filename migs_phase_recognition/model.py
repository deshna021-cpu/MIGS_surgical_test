import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


class TemporalShift(nn.Module):
    def __init__(self, clip_frames=8, shift_fraction=1 / 8):
        super().__init__()
        self.clip_frames = clip_frames
        self.shift_fraction = shift_fraction

    def forward(self, x):
        batch_frames = x.shape[0]
        batch_size = batch_frames // self.clip_frames
        channels = x.shape[1]
        x = x.reshape(batch_size, self.clip_frames, channels, *x.shape[2:])
        shifted = torch.zeros_like(x)
        shift_width = max(1, int(channels * self.shift_fraction))

        shifted[:, 1:, :shift_width] = x[:, :-1, :shift_width]
        shifted[:, :-1, shift_width: 2 * shift_width] = x[:, 1:, shift_width: 2 * shift_width]
        shifted[:, :, 2 * shift_width:] = x[:, :, 2 * shift_width:]
        return shifted.reshape(batch_frames, channels, *x.shape[3:])


class SurgicalPhaseRecognizer(nn.Module):
    def __init__(self, num_classes, clip_frames=8, pretrained=True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.temporal_shift = TemporalShift(clip_frames)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(576, num_classes),
        )

    def forward(self, x):
        batch_size, channels, clip_frames, height, width = x.shape
        if clip_frames != self.temporal_shift.clip_frames:
            raise ValueError(
                f"Expected {self.temporal_shift.clip_frames} frames, got {clip_frames}"
            )

        x = x.permute(0, 2, 1, 3, 4).reshape(
            batch_size * clip_frames, channels, height, width
        )
        x = self.temporal_shift(x)
        x = self.features(x)
        x = self.pool(x).flatten(1)
        x = x.reshape(batch_size, clip_frames, -1).mean(dim=1)
        return self.classifier(x)
