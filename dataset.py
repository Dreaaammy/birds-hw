import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.models import ResNet18_Weights
from torchvision.transforms import functional as TF

IMAGENET = ResNet18_Weights.IMAGENET1K_V1.transforms()
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
APPLEDOUBLE = bytes.fromhex("00 05 16 07")  # Метаданные macOS, RFC 1740, приложение B.
FOREGROUND = 255
GT_THRESHOLD = FOREGROUND // 2 + 1  # Ближайшая из двух меток 0 и 255.


def index_files(folder, extensions):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    files = {}
    for path in folder.rglob("*"):
        if path.suffix.lower() not in extensions or not path.is_file():
            continue
        if path.name.startswith("._"):
            with path.open("rb") as f:
                if f.read(len(APPLEDOUBLE)) == APPLEDOUBLE:
                    continue
        key = path.relative_to(folder).with_suffix("")
        if key in files:
            raise ValueError(f"Два файла для {key}: {files[key]} и {path}")
        files[key] = path
    return dict(sorted(files.items()))


def find_pairs(split_dir):
    images = index_files(split_dir / "images", IMAGE_EXTENSIONS)
    masks = index_files(split_dir / "gt", {".png"})
    unmatched = images.keys() ^ masks.keys()
    if unmatched:
        key = min(unmatched)
        raise ValueError(f"Файл без пары: {images.get(key) or masks[key]}")
    if not images:
        raise ValueError(f"Пустой набор: {split_dir}")
    return [(path, masks[key]) for key, path in images.items()]


def read_rgb(path):
    with Image.open(path) as image:
        if image.mode.startswith("I;16"):
            # Старший байт переводит полный диапазон 16-битного PNG в 8 бит.
            image = Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))
        return image.convert("RGB")


def read_mask(path):
    with Image.open(path) as mask:
        if mask.format != "PNG":
            raise ValueError(f"Ожидалась PNG-маска: {path}")
        if mask.mode.startswith("I"):
            return mask.convert("I")  # Сохраняем значения 16-битного PNG без обрезки до 255.
        if mask.mode == "P":
            mask = mask.convert("RGB")
        return mask.getchannel(0).convert("L")


def prepare_image(image, size):
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    return TF.normalize(TF.to_tensor(image), IMAGENET.mean, IMAGENET.std)


def binary_mask(mask, threshold=GT_THRESHOLD):
    return TF.pil_to_tensor(mask) >= threshold


class BirdDataset(Dataset):
    def __init__(self, split_dir, size, *, training=False, flip_prob=0.0, color_jitter=0.0):
        self.pairs = find_pairs(Path(split_dir))
        self.size = size
        self.training = training
        self.flip_prob = flip_prob
        self.color_jitter = color_jitter

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        image = read_rgb(image_path)
        mask = read_mask(mask_path)
        if image.size != mask.size:
            raise ValueError(f"Размеры не совпали: {image_path} {image.size}, "
                             f"{mask_path} {mask.size}")

        if self.training:
            if torch.rand(()) < self.flip_prob:
                image, mask = TF.hflip(image), TF.hflip(mask)
            if self.color_jitter:
                bounds = (1 - self.color_jitter, 1 + self.color_jitter)
                image = TF.adjust_brightness(image, random.uniform(*bounds))
                image = TF.adjust_contrast(image, random.uniform(*bounds))
            mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)

        return prepare_image(image, self.size), binary_mask(mask)


def collate_validation(batch):
    # Оригинальные маски в одном батче могут иметь разные размеры.
    images, masks = zip(*batch, strict=True)
    return torch.stack(images), masks


def image_batches(paths, size, batch_size):
    if batch_size < 1:
        raise ValueError("Размер батча должен быть положительным")
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start:start + batch_size]
        images, sizes = [], []
        for path in batch_paths:
            image = read_rgb(path)
            sizes.append((image.height, image.width))
            images.append(prepare_image(image, size))
        yield torch.stack(images), batch_paths, sizes
