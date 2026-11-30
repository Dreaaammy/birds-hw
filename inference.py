from pathlib import Path

import torch

from metrics import predict_mask
from model import UNet


def inference_args(parser):
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--batch-size", type=int, help="По умолчанию из чекпоинта")


def load_model(checkpoint, device, fast=False):
    model = UNet(pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.eval().to(device)
    if not fast:
        return model
    if device.type == "cpu":
        return model.to(memory_format=torch.channels_last)
    return model.half()


@torch.inference_mode()
def infer_masks(model, images, sizes, *, threshold_first=False):
    weight = model.encoder.conv1.weight
    layout = torch.contiguous_format
    if weight.is_contiguous(memory_format=torch.channels_last):
        layout = torch.channels_last
    images = images.to(device=weight.device, dtype=weight.dtype, memory_format=layout)
    logits = model(images).float().cpu()
    return [
        predict_mask(logit, size, threshold_first=threshold_first)
        for logit, size in zip(logits, sizes, strict=True)
    ]
