import argparse
import csv
import hashlib
import math
import random
from datetime import datetime
from pathlib import Path

import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dataset import BirdDataset, collate_validation
from metrics import image_iou, predict_mask
from model import UNet, select_device


def bce_dice(logits, target):
    prob = logits.sigmoid().flatten(1)
    mask = target.flatten(1)
    intersection = (prob * mask).sum(1)
    # Один пиксель сглаживания позволяет считать Dice и для пустой маски.
    dice = (2 * intersection + 1) / (prob.sum(1) + mask.sum(1) + 1)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    return (bce + (1 - dice).mean()) / 2


def train_epoch(model, loader, optimizer, device, criterion=F.binary_cross_entropy_with_logits):
    model.train()
    total_loss = 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(images)
    return total_loss / len(loader.dataset)


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    iou_sum = 0.0
    for images, masks in loader:
        logits = model(images.to(device)).cpu()
        for logit, mask in zip(logits, masks, strict=True):
            prediction = predict_mask(logit, mask.shape[-2:])
            iou_sum += image_iou(prediction, mask)
    return iou_sum / len(loader.dataset)


def make_loaders(data_root, cfg):
    train_set = BirdDataset(
        data_root / "train", cfg["size"], training=True,
        flip_prob=cfg["flip_prob"], color_jitter=cfg.get("color_jitter", 0.0),
    )
    val_set = BirdDataset(data_root / "val", cfg["size"])
    loader_args = dict(batch_size=cfg["batch_size"], num_workers=cfg["workers"])
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, collate_fn=collate_validation, **loader_args)
    return train_loader, val_loader


def make_optimizer(model, cfg):
    for key in ("encoder_lr", "decoder_lr", "weight_decay"):
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} должен быть конечным неотрицательным числом")
    decoder_params = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    return torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": cfg["encoder_lr"]},
        {"params": decoder_params, "lr": cfg["decoder_lr"]},
    ], weight_decay=cfg["weight_decay"])


def save_best(run_dir, model, cfg, epoch, iou):
    checkpoint = {"model": model.state_dict(), "config": cfg, "epoch": epoch, "val_iou": iou}
    tmp = run_dir / "best.pt.tmp"
    torch.save(checkpoint, tmp)
    tmp.replace(run_dir / "best.pt")


def training_config(cfg):
    integers = {"size": 1, "batch_size": 1, "epochs": 1, "workers": 0}
    required = integers.keys() | {
        "seed", "pretrained", "flip_prob", "encoder_lr", "decoder_lr", "weight_decay",
    }
    optional = {"loss", "color_jitter", "init_sha256"}
    if not isinstance(cfg, dict):
        raise ValueError("Конфиг должен быть словарём YAML")
    missing, unknown = required - cfg.keys(), cfg.keys() - required - optional
    if missing or unknown:
        raise ValueError(f"Пропущенные параметры: {sorted(missing)}. "
                         f"Неизвестные: {sorted(map(str, unknown))}")
    cfg = cfg.copy()
    cfg.setdefault("loss", "bce")
    cfg.setdefault("color_jitter", 0.0)
    for key, minimum in integers.items():
        if type(cfg[key]) is not int or cfg[key] < minimum:
            raise ValueError(f"{key} должен быть целым числом от {minimum}")
    if type(cfg["seed"]) is not int:
        raise ValueError("seed должен быть целым числом")
    if type(cfg["pretrained"]) is not bool:
        raise ValueError("pretrained должен быть true или false")
    if cfg["loss"] not in ("bce", "bce_dice"):
        raise ValueError("loss должен быть bce или bce_dice")
    for key in ("flip_prob", "color_jitter"):
        value = cfg[key]
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{key} должен быть от 0 до 1")
    return cfg


def initial_model(cfg, init_weights):
    expected = cfg.get("init_sha256")
    if init_weights is None:
        if expected:
            raise ValueError("Для этого конфига передайте исходный чекпоинт через --init-weights")
        return UNet(pretrained=cfg["pretrained"]), 0
    with init_weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        if expected and expected != digest:
            raise ValueError("SHA-256 исходных весов не совпадает с конфигом")
        file.seek(0)
        checkpoint = torch.load(file, map_location="cpu", weights_only=True)
    epoch = checkpoint["epoch"]
    if epoch >= cfg["epochs"]:
        raise ValueError("Целевое число эпох должно быть больше эпохи исходных весов")
    model = UNet(pretrained=False)
    model.load_state_dict(checkpoint["model"])
    cfg["init_sha256"] = digest
    return model, epoch


def train(cfg, data_root, run_dir, device, init_weights=None):
    cfg = training_config(cfg)
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    train_loader, val_loader = make_loaders(data_root, cfg)
    model, start_epoch = initial_model(cfg, init_weights)
    model.to(device)
    # При дообучении берём веса, а AdamW запускаем заново.
    optimizer = make_optimizer(model, cfg)
    losses = {"bce": F.binary_cross_entropy_with_logits, "bce_dice": bce_dice}
    criterion = losses[cfg["loss"]]
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    counts = f"train={len(train_loader.dataset)} val={len(val_loader.dataset)}"
    print(f"{run_dir} | {device} | {counts}", flush=True)
    best_iou = -float("inf")
    with (run_dir / "history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_iou"])
        for epoch in range(start_epoch + 1, cfg["epochs"] + 1):
            loss = train_epoch(model, train_loader, optimizer, device, criterion)
            iou = validate(model, val_loader, device)
            if iou > best_iou:
                best_iou = iou
                save_best(run_dir, model, cfg, epoch, iou)
            writer.writerow([epoch, loss, iou])
            f.flush()
            print(f"epoch={epoch} loss={loss:.4f} val_iou={iou:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--init-weights", type=Path, help="Дообучение из чекпоинта с новым AdamW")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = args.runs_dir / f"{args.config.stem}-{stamp}"
    train(cfg, args.data_root, run_dir, select_device(args.device), args.init_weights)


if __name__ == "__main__":
    main()
