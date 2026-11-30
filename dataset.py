import random
from itertools import batched
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.models import ResNet18_Weights
from torchvision.transforms import functional as TF


IMAGENET = ResNet18_Weights.IMAGENET1K_V1.transforms()
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
FOREGROUND = 255


def index_files(folder, extensions):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in extensions or path.name.startswith("._") or not path.is_file():
            continue
        key = path.relative_to(folder).with_suffix("")
        if key in files:
            raise ValueError(f"Два файла для {key}: {files[key]} и {path}")
        files[key] = path
    return files


def find_pairs(split_dir):
    images = index_files(split_dir / "images", IMAGE_EXTENSIONS)
    masks = index_files(split_dir / "gt", {".png"})
    unmatched = images.keys() ^ masks.keys()
    if unmatched:
        key = min(unmatched)
        raise ValueError(f"Файл без пары: {images.get(key) or masks[key]}")
    if not images:
        raise ValueError(f"Пустой набор: {split_dir}")
    return [(images[key], masks[key]) for key in sorted(images)]


def read_mask(path):
    with Image.open(path) as mask:
        if mask.mode.startswith("I"):
            return mask.convert("I")  # Сохраняем значения 16-битного PNG без обрезки до 255.
        if mask.mode == "P":
            mask = mask.convert("RGB")
        return mask.getchannel(0).convert("L")


def prepare_image(image, size):
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    return TF.normalize(TF.to_tensor(image), IMAGENET.mean, IMAGENET.std)


def binary_mask(mask):
    # Промежуточный оттенок относим к ближайшей метке: 0 или 255.
    return TF.pil_to_tensor(mask) > FOREGROUND // 2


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
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        mask = read_mask(mask_path)
        if image.size != mask.size:
            raise ValueError(f"Размеры не совпали: {image_path} {image.size}, {mask_path} {mask.size}")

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
    images, masks = zip(*batch)
    return torch.stack(images), masks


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
