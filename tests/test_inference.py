import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from evaluate import evaluate
from model import UNet
from predict import predict


class InferenceTest(unittest.TestCase):
    def test_existing_output_with_unrelated_mask(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            photos, masks = root / "images", root / "predictions"
            photos.mkdir()
            masks.mkdir()
            Image.new("L", (1, 1)).save(photos / "new.png")
            Image.new("L", (1, 1)).save(masks / "old.png")
            with self.assertRaisesRegex(ValueError, "другого набора"):
                predict(root / "unused.pt", photos, masks, torch.device("cpu"))
            self.assertEqual([p.name for p in masks.iterdir()], ["old.png"])

    def test_folder_without_masks_and_saved_iou(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images, output = root / "images", root / "predictions"
            model = UNet(pretrained=False)
            with torch.no_grad():
                model.head.weight.zero_()
                model.head.bias.fill_(1)
            weights = root / "weights.pt"
            torch.save({"model": model.state_dict(), "config": {"size": 32, "batch_size": 2}}, weights)

            examples = [("a/bird.1.jpeg", "L", (11, 7)), ("b/bird.1.png", "RGB", (5, 19))]
            for name, mode, size in examples:
                path = images / name
                path.parent.mkdir(parents=True)
                Image.new(mode, size).save(path)
            count = predict(weights, images, output, torch.device("cpu"))
            self.assertEqual(count, len(examples))

            gt = root / "gt"
            for i, (name, _, size) in enumerate(examples):
                rel = Path(name).with_suffix(".png")
                with Image.open(output / rel) as mask:
                    self.assertEqual((mask.format, mask.mode, mask.size), ("PNG", "L", size))
                    self.assertEqual(mask.getextrema(), (255, 255))
                (gt / rel).parent.mkdir(parents=True)
                Image.new("L", size, 255 if i == 0 else 0).save(gt / rel)
            self.assertEqual(evaluate(output, gt), (2, 0.5))
            with self.assertRaisesRegex(ValueError, "разметки gt"):
                predict(weights, images, gt, torch.device("cpu"))
            self.assertEqual(evaluate(output, gt), (2, 0.5))

            Image.new("L", (11, 7), 1).save(output / "a/bird.1.png")
            with self.assertRaisesRegex(ValueError, "кроме 0 и 255"):
                evaluate(output, gt)
            (output / "a/bird.1.png").unlink()
            with self.assertRaisesRegex(ValueError, "Файл без пары"):
                evaluate(output, gt)
