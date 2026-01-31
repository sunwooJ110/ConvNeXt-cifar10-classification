import torch.nn as nn
from torchvision import models as tvm

from .convnext import convnext_tiny_custom


def create_model(cfg):
    name = cfg["model"]
    num_classes = int(cfg["num_classes"])

    if name == "convnext_tiny_custom":
        drop_path = float(cfg.get("drop_path", 0.0))
        layer_scale_init = float(cfg.get("layer_scale_init", 1e-6))
        model = convnext_tiny_custom(
            num_classes=num_classes,
            drop_path_rate=drop_path,
            layer_scale_init_value=layer_scale_init,
        )
        return model

    if name == "resnext50_32x4d":
        model = tvm.resnext50_32x4d(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if name == "swin_tiny":
        try:
            model = tvm.swin_t(weights=None)
        except Exception:
            model = tvm.swin_tiny(weights=None)
        model.head = nn.Linear(model.head.in_features, num_classes)
        return model

    raise ValueError(f"Unknown model name: {name}")
