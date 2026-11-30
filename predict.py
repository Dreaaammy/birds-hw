import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from PIL import Image

from dataset import FOREGROUND, IMAGE_EXTENSIONS, image_batches, index_files
from inference import infer_masks, inference_args, load_model
from model import select_device


def save_mask(mask, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        Image.fromarray(mask[0].numpy().astype("uint8") * FOREGROUND).save(tmp, format="PNG")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def check_output(images, output):
    images, output = images.resolve(), output.resolve()
    if output.is_relative_to(images) or images.is_relative_to(output):
        raise ValueError("Выберите отдельные папки для исходных фото и результатов")
    gt = images.parent / "gt"
    if images.name == "images" and gt.is_dir() and output.is_relative_to(gt.resolve()):
        raise ValueError("Выберите папку результата вне исходной разметки gt")
    if output.exists():
        existing = index_files(output, {".png"})
        if existing:
            extra = existing.keys() - index_files(images, IMAGE_EXTENSIONS).keys()
            if extra:
                raise ValueError(f"В папке результата есть маска от другого набора: {existing[min(extra)]}")


def predict(weights, images, output, device, batch_size=None, fast=False):
    check_output(images, output)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = load_model(checkpoint, device, fast)
    cfg = checkpoint["config"]
    if batch_size is None:
        batch_size = cfg["batch_size"]
    count = 0
    for batch, paths, sizes in image_batches(images, cfg["size"], batch_size):
        masks = infer_masks(model, batch, sizes)
        for path, mask in zip(paths, masks):
            dest = output / path.relative_to(images).with_suffix(".png")
            save_mask(mask, dest)
            count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    inference_args(parser)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    n = predict(args.weights, args.images, args.output, select_device(args.device), args.batch_size, args.fast)
    print(f"Сохранено масок: {n} в {args.output}")
