import torch
from torch.nn import functional as F


def predict_mask(logit, size, *, threshold_first=False):
    if threshold_first:
        mask = (logit >= 0).float()
        return F.interpolate(mask[None], size=size, mode="nearest")[0].bool()
    logit = F.interpolate(logit[None], size=size, mode="bilinear", align_corners=False)[0]
    return logit >= 0  # sigmoid(0) = 0.5


def image_iou(prediction, target):
    if prediction.shape != target.shape:
        raise ValueError(f"Размеры масок не совпали: {prediction.shape}, {target.shape}")
    union = torch.count_nonzero(prediction | target).item()
    if union == 0:
        return 1.0
    return torch.count_nonzero(prediction & target).item() / union
