import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader

from dataset import BirdDataset, collate_validation
from inference import infer_masks, inference_args, load_model
from metrics import image_iou
from model import select_device


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def hardware(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True)
        return cpu.strip()
    return platform.processor() or platform.machine()


def timed_masks(model, images, sizes, device):
    synchronize(device)
    start = time.perf_counter()
    masks = infer_masks(model, images, sizes)
    synchronize(device)
    return masks, time.perf_counter() - start


def measure(models, loader, device, warmup, repeats):
    passes = {name: [] for name in models}
    iou_sums = dict.fromkeys(models, 0.0)
    warmed_sizes = set()
    count = len(loader.dataset)
    for repeat in range(repeats):
        seconds = dict.fromkeys(models, 0.0)
        for batch_index, (images, targets) in enumerate(loader):
            sizes = [target.shape[-2:] for target in targets]
            if len(images) not in warmed_sizes:
                for model in models.values():
                    for _ in range(warmup):
                        infer_masks(model, images, sizes)
                warmed_sizes.add(len(images))

            # Чередуем режимы, чтобы каждый побывал первым в замере.
            order = models if (batch_index + repeat) % 2 == 0 else reversed(models)
            predictions = {}
            for name in order:
                predictions[name], elapsed = timed_masks(models[name], images, sizes, device)
                seconds[name] += elapsed
            if repeat == 0:
                for name, masks in predictions.items():
                    pairs = zip(masks, targets, strict=True)
                    iou_sums[name] += sum(image_iou(pred, target) for pred, target in pairs)
        for name in models:
            passes[name].append(seconds[name] * 1000 / count)

    return {
        name: {"ms_per_image": mean(times), "passes_ms_per_image": times,
               "mean_iou": iou_sums[name] / count}
        for name, times in passes.items()
    }


def benchmark(args):
    if min(args.warmup, args.repeats) < 1:
        raise ValueError("Нужны прогрев и хотя бы один измеренный проход")
    device = select_device(args.device)
    with args.weights.open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
        weights.seek(0)
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    batch_size = cfg["batch_size"] if args.batch_size is None else args.batch_size
    dataset = BirdDataset(args.split, cfg["size"])
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_validation)
    models = {
        "pytorch": load_model(checkpoint, device),
        "fast": load_model(checkpoint, device, fast=True),
    }
    modes = measure(models, loader, device, args.warmup, args.repeats)
    plain, fast = modes["pytorch"], modes["fast"]
    return {
        "weights_sha256": digest, "python": platform.python_version(), "os": platform.platform(),
        "device": str(device), "hardware": hardware(device), "torch": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(), "images": len(dataset), "batch_size": batch_size,
        "warmup": args.warmup, "repeats": args.repeats, **modes,
        "speedup": plain["ms_per_image"] / fast["ms_per_image"],
        "iou_drop": plain["mean_iou"] - fast["mean_iou"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    inference_args(parser)
    parser.add_argument("--split", type=Path, required=True, help="Папка с images/ и gt/")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = json.dumps(benchmark(args), indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(summary + "\n", encoding="utf-8")
    print(summary)
