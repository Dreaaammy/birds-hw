import argparse
import json
import platform
import subprocess
import time
from pathlib import Path
from statistics import mean

import torch

from dataset import index_files
from evaluate import target_mask
from metrics import image_iou
from predict import image_batches, infer_masks, inference_args, load_model, select_device


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def hardware(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if platform.system() == "Darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return platform.processor() or platform.machine()


def benchmark(args):
    if min(args.warmup, args.repeats) < 1:
        raise ValueError("Нужны прогрев и хотя бы один измеренный проход")
    device = select_device(args.device)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    batch_size = cfg["batch_size"] if args.batch_size is None else args.batch_size
    models = [load_model(checkpoint, device, fast) for fast in (False, True)]
    seconds = [[0.0] * args.repeats for model in models]
    iou_sums = [0.0, 0.0]
    root = args.split / "images"
    truth = index_files(args.split / "gt", {".png"})
    warmed = set()
    count = 0

    for i, (images, paths, sizes) in enumerate(image_batches(root, cfg["size"], batch_size)):
        targets = [target_mask(truth[p.relative_to(root).with_suffix("")]) for p in paths]
        if len(paths) not in warmed:
            for model in models:
                for _ in range(args.warmup):
                    infer_masks(model, images, sizes)
            warmed.add(len(paths))
        for repeat in range(args.repeats):
            # Меняем порядок методов, чтобы один из них не был постоянно первым.
            order = (0, 1) if (i + repeat) % 2 == 0 else (1, 0)
            for j in order:
                synchronize(device)
                start = time.perf_counter()
                masks = infer_masks(models[j], images, sizes)
                synchronize(device)
                seconds[j][repeat] += time.perf_counter() - start
                if repeat == 0:
                    iou_sums[j] += sum(image_iou(m, g) for m, g in zip(masks, targets))
        count += len(paths)
    if count != len(truth):
        raise ValueError("Число изображений и масок разное")

    result = dict(device=str(device), hardware=hardware(device), torch=str(torch.__version__),
                  cpu_threads=torch.get_num_threads(), images=count, batch_size=batch_size,
                  warmup=args.warmup, repeats=args.repeats)
    for j, name in enumerate(["pytorch", "fast"]):
        times = [s * 1000 / count for s in seconds[j]]
        result[name] = dict(ms_per_image=mean(times), passes_ms_per_image=times, mean_iou=iou_sums[j] / count)
    result["speedup"] = result["pytorch"]["ms_per_image"] / result["fast"]["ms_per_image"]
    result["iou_drop"] = result["pytorch"]["mean_iou"] - result["fast"]["mean_iou"]
    return result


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
