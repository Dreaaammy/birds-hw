import argparse
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from PIL import Image

from dataset import IMAGE_EXTENSIONS, index_files, prepare_image
from metrics import predict_mask
from model import UNet


def inference_args(parser):
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--batch-size", type=int, help="По умолчанию из чекпоинта")


def select_device(device):
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_model(checkpoint, device, fast=False):
    model = UNet(pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.eval().to(device)
    if fast:
        if device.type == "cpu":
            model.to(memory_format=torch.channels_last)
        else:
            model.half()
    return model


def image_batches(root, size, batch_size):
    files = index_files(root, IMAGE_EXTENSIONS)
    if not files:
        raise ValueError(f"Нет изображений в {root}")
    for paths in batched(files.values(), batch_size):
        images, sizes = [], []
        for path in paths:
            with Image.open(path) as image:
                sizes.append((image.height, image.width))
                images.append(prepare_image(image.convert("RGB"), size))
        yield torch.stack(images), paths, sizes


@torch.inference_mode()
def infer_masks(model, images, sizes):
    weight = model.encoder.conv1.weight
    layout = torch.contiguous_format
    if weight.is_contiguous(memory_format=torch.channels_last):
        layout = torch.channels_last
    logits = model(images.to(weight, memory_format=layout)).float().cpu()
    return [predict_mask(logit, size) for logit, size in zip(logits, sizes)]


def save_mask(mask, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        Image.fromarray(mask[0].numpy().astype("uint8") * 255).save(tmp, format="PNG")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def predict(weights, images, output, device, batch_size=None, fast=False):
    if output.resolve().is_relative_to(images.resolve()) or images.resolve().is_relative_to(output.resolve()):
        raise ValueError("Выберите отдельные папки для исходных фото и результатов")
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = load_model(checkpoint, device, fast)
    cfg = checkpoint["config"]
    batches = image_batches(images, cfg["size"], cfg["batch_size"] if batch_size is None else batch_size)
    count = 0
    for batch, paths, sizes in batches:
        for path, mask in zip(paths, infer_masks(model, batch, sizes)):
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
