import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from filelock import FileLock
from PIL import Image

from dataset import FOREGROUND, IMAGE_EXTENSIONS, image_batches, index_files
from inference import infer_masks, inference_args, load_model
from model import select_device


def check_output(images, output, names):
    if output.is_relative_to(images) or images.is_relative_to(output):
        raise ValueError("Выберите отдельные папки для исходных фото и результатов")

    if output.exists():
        existing = index_files(output, {".png"})
        extra = {p.relative_to(output) for p in existing.values()} - names
        if extra:
            raise ValueError(f"В папке результата есть маска от другого набора: {min(extra)}")
        for name in names:
            dest = output / name
            if dest.parent.resolve() != dest.parent or dest.is_dir():
                raise ValueError(f"Ожидался файл внутри папки результата: {dest}")


def publish_masks(staged, output, names):
    if not output.exists():
        staged.rename(output)
        return

    # Сохраняем посторонние файлы. Все предсказанные PNG уже готовы в staged.
    def skip_predictions(directory, entries):
        parent = Path(directory).relative_to(output)
        return [entry for entry in entries if parent / entry in names]

    shutil.copytree(output, staged, symlinks=True, dirs_exist_ok=True, ignore=skip_predictions)
    previous = staged.parent / "previous"
    output.rename(previous)
    try:
        staged.rename(output)
    except BaseException:
        previous.rename(output)
        raise


def predict(weights, images, output, device, batch_size=None, fast=False, *, threshold_first=False):
    for folder in {output.absolute(), output.resolve()}:
        for parent in (folder, *folder.parents):
            if parent.name == "gt" and (parent.parent / "images").is_dir():
                raise ValueError("Выберите папку результата вне исходной разметки gt")
    images, output = images.resolve(), output.resolve()
    paths = list(index_files(images, IMAGE_EXTENSIONS).values())
    if not paths:
        raise ValueError(f"Нет изображений в {images}")
    names = {p: p.relative_to(images).with_suffix(".png") for p in paths}
    expected = set(names.values())
    check_output(images, output, expected)

    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = load_model(checkpoint, device, fast)
    cfg = checkpoint["config"]
    if batch_size is None:
        batch_size = cfg["batch_size"]

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        # Заменяем старые маски только после обработки всех фото.
        staged = Path(tmp) / "masks"
        for batch, batch_paths, sizes in image_batches(paths, cfg["size"], batch_size):
            masks = infer_masks(model, batch, sizes, threshold_first=threshold_first)
            for path, mask in zip(batch_paths, masks, strict=True):
                dest = staged / names[path]
                dest.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask[0].numpy().astype("uint8") * FOREGROUND).save(dest)

        with FileLock(output.with_name(f".{output.name}.predict.lock")):
            check_output(images, output, expected)
            publish_masks(staged, output, expected)
    return len(names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    inference_args(parser)
    parser.add_argument("--images", type=Path, required=True, help="Папка с фото test/images")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--threshold-first", action="store_true",
                        help="Эксперимент с порогом до масштабирования")
    args = parser.parse_args()
    n = predict(args.weights, args.images, args.output, select_device(args.device),
                args.batch_size, args.fast, threshold_first=args.threshold_first)
    print(f"Сохранено масок: {n} в {args.output}")
