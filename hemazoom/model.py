"""HemaZoom network: one ImageNet-initialised DenseNet161 shared by the three planes.

Each plane yields one logit from global average pooling and a single linear unit.
The patient probability is the mean of the three plane probabilities. Module names
(encoder, head.baseline) match the released checkpoints so they load with strict=True.
"""
import re

import torch
from torch import nn
from torchvision.models import DenseNet161_Weights, densenet161

_LEGACY_KEY = re.compile(r'^(.*denselayer\d+\.(?:norm|relu|conv))\.([12]\.(?:weight|bias|running_mean|running_var))$')


def imagenet_state(source):
    """ImageNet DenseNet161 weights from 'imagenet' (torchvision download) or a local file."""
    if source == 'imagenet':
        state = torch.hub.load_state_dict_from_url(DenseNet161_Weights.IMAGENET1K_V1.url, map_location='cpu',
                                                   weights_only=True)
    else:
        state = torch.load(source, map_location='cpu', weights_only=True)
    return {_LEGACY_KEY.sub(r'\1\2', key): value for key, value in state.items()}


class PlaneHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.baseline = nn.Linear(channels, 1)

    def forward(self, features):
        return self.baseline(features.mean(dim=(-1, -2))).squeeze(-1)


class HemaZoom(nn.Module):
    def __init__(self, pretrained=None):
        super().__init__()
        base = densenet161(weights=None)
        if pretrained:
            base.load_state_dict(imagenet_state(pretrained), strict=True)
        self.encoder = nn.Sequential(base.features, nn.ReLU())
        self.head = PlaneHead(base.classifier.in_features)

    def forward(self, images):
        """images: patients x 3 planes x 3 windows x H x W -> logits: patients x 3 planes."""
        if images.ndim != 5 or images.shape[1:3] != (3, 3):
            raise ValueError('expected patients x 3 planes x 3 windows x H x W')
        n = images.shape[0]
        features = self.encoder(images.flatten(0, 1).contiguous(memory_format=torch.channels_last))
        return self.head(features).reshape(n, 3).float()


def load_checkpoint(path, device='cpu'):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    state = saved['model'] if isinstance(saved, dict) and 'model' in saved else saved
    model = HemaZoom(pretrained=None)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
