import argparse
import csv
from datetime import datetime
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from dataset import BirdDataset, collate_validation
from metrics import image_iou, predict_mask
from model import UNet


def train_epoch(model, loader, optimizer, device):
    model.train()
    criterion = nn.BCEWithLogitsLoss()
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
        for logit, mask in zip(logits, masks):
            prediction = predict_mask(logit, mask.shape[-2:])
            iou_sum += image_iou(prediction, mask)
    return iou_sum / len(loader.dataset)


def train(cfg, data_root, run_dir, device):
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    train_set = BirdDataset(data_root / "train", cfg["size"], training=True, flip_prob=cfg["flip_prob"])
    val_set = BirdDataset(data_root / "val", cfg["size"])
    loader_args = dict(batch_size=cfg["batch_size"], num_workers=cfg["workers"])
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, collate_fn=collate_validation, **loader_args)

    model = UNet(pretrained=cfg["pretrained"]).to(device)
    decoder_params = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": cfg["encoder_lr"]},
        {"params": decoder_params, "lr": cfg["decoder_lr"]},
    ], weight_decay=cfg["weight_decay"])

    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"{run_dir} | {device} | train={len(train_set)} val={len(val_set)}", flush=True)
    best_iou = -1.0
    with (run_dir / "history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_iou"])
        for epoch in range(1, cfg["epochs"] + 1):
            loss = train_epoch(model, train_loader, optimizer, device)
            iou = validate(model, val_loader, device)
            if iou > best_iou:
                best_iou = iou
                checkpoint = {"model": model.state_dict(), "config": cfg, "epoch": epoch, "val_iou": iou}
                tmp = run_dir / "best.pt.tmp"
                torch.save(checkpoint, tmp)
                tmp.replace(run_dir / "best.pt")
            writer.writerow([epoch, loss, iou])
            f.flush()
            print(f"epoch={epoch} loss={loss:.4f} val_iou={iou:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()

    device = args.device
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        if torch.cuda.is_available():
            device = "cuda"
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    train(cfg, args.data_root, args.runs_dir / f"{args.config.stem}-{stamp}", device)


if __name__ == "__main__":
    main()
