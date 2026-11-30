import argparse
from pathlib import Path

from torchvision.transforms.functional import pil_to_tensor

from dataset import FOREGROUND, binary_mask, index_files, read_mask
from metrics import image_iou


def target_mask(path):
    return binary_mask(read_mask(path))


def evaluate(predictions, gt):
    pred_files = index_files(predictions, {".png"})
    gt_files = index_files(gt, {".png"})
    if not gt_files:
        raise ValueError(f"Пустая разметка: {gt}")
    unmatched = gt_files.keys() ^ pred_files.keys()
    if unmatched:
        raise ValueError(f"Файл без пары: {min(unmatched)}")
    total = 0.0
    for key, path in gt_files.items():
        pred = pil_to_tensor(read_mask(pred_files[key]))
        if ((pred != 0) & (pred != FOREGROUND)).any():
            raise ValueError(f"В предсказании есть значения кроме 0 и 255: {pred_files[key]}")
        total += image_iou(pred == FOREGROUND, target_mask(path))
    return len(gt_files), total / len(gt_files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    args = parser.parse_args()
    count, score = evaluate(args.predictions, args.gt)
    print(f"images={count} mean_iou={score:.8f}")
