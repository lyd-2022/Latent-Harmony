import torch.nn as nn


class VGGFeatureExtractor(nn.Module):
    """Fallback VGG feature extractor placeholder.

    Returns a dict with requested layer names, each mapped to the input itself.
    """

    def __init__(self, layer_name_list, vgg_type='vgg19', use_input_norm=True, range_norm=False):
        super().__init__()
        self.layer_name_list = list(layer_name_list)

    def forward(self, x):
        return {name: x for name in self.layer_name_list}