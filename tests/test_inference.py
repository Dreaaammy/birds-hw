import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image, UnidentifiedImageError

from evaluate import evaluate
from model import UNet
from predict import predict, publish_masks


class InferenceTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_existing_output_with_unrelated_mask(self):
        photos, masks = self.root / "images", self.root / "predictions"
        photos.mkdir()
        masks.mkdir()
        Image.new("L", (1, 1)).save(photos / "new.png")
        Image.new("L", (1, 1)).save(masks / "old.png")
        with self.assertRaisesRegex(ValueError, "другого набора"):
            predict(self.root / "unused.pt", photos, masks, torch.device("cpu"))
        self.assertEqual([p.name for p in masks.iterdir()], ["old.png"])

    def test_folder_without_masks_and_saved_iou(self):
        images, output = self.root / "images", self.root / "predictions"
        model = UNet(pretrained=False)
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.fill_(1)
        weights = self.root / "weights.pt"
        torch.save({"model": model.state_dict(), "config": {"size": 32, "batch_size": 2}}, weights)

        examples = [("a/bird.1.jpeg", "L", (11, 7)), ("b/bird.1.png", "RGB", (5, 19))]
        for name, mode, size in examples:
            path = images / name
            path.parent.mkdir(parents=True)
            Image.new(mode, size).save(path)
        count = predict(weights, images, output, torch.device("cpu"))
        self.assertEqual(count, len(examples))

        gt = self.root / "gt"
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

    def test_evaluate_rejects_invalid_or_missing_prediction(self):
        gt, pred = self.root / "gt", self.root / "pred"
        gt.mkdir()
        pred.mkdir()
        Image.new("L", (2, 2)).save(gt / "bird.png")
        Image.new("L", (2, 2), 1).save(pred / "bird.png")
        with self.assertRaisesRegex(ValueError, "кроме 0 и 255"):
            evaluate(pred, gt)
        (pred / "bird.png").unlink()
        with self.assertRaisesRegex(ValueError, "Файл без пары"):
            evaluate(pred, gt)

    def test_corrupt_late_photo_preserves_previous_masks(self):
        images, output = self.root / "images", self.root / "predictions"
        images.mkdir()
        output.mkdir()
        Image.new("L", (2, 2)).save(images / "first.png")
        (images / "last.jpg").write_bytes(b"broken photo")
        Image.new("L", (2, 2)).save(output / "first.png")
        old = (output / "first.png").read_bytes()

        checkpoint = {"config": {"size": 2, "batch_size": 1}}
        mask = torch.ones(1, 2, 2, dtype=torch.bool)
        with (patch("predict.torch.load", return_value=checkpoint),
              patch("predict.load_model"), patch("predict.infer_masks", return_value=[mask])):
            with self.assertRaises(UnidentifiedImageError):
                predict(self.root / "weights.pt", images, output, torch.device("cpu"))
        self.assertEqual((output / "first.png").read_bytes(), old)
        self.assertEqual(list(output.iterdir()), [output / "first.png"])

    def test_mask_must_be_png(self):
        for part in ["pred", "gt"]:
            (self.root / part).mkdir()
        Image.new("L", (2, 2)).save(self.root / "gt/a.png")
        Image.new("L", (2, 2)).save(self.root / "pred/a.png", format="JPEG")
        with self.assertRaisesRegex(ValueError, "PNG-маска"):
            evaluate(self.root / "pred", self.root / "gt")

    def test_gt_threshold_only_changes_intermediate_pixels(self):
        gt, pred = self.root / "gt", self.root / "pred"
        gt.mkdir()
        pred.mkdir()
        Image.frombytes("L", (4, 1), bytes([0, 51, 204, 255])).save(gt / "a.png")
        Image.frombytes("L", (4, 1), bytes([0, 0, 255, 255])).save(pred / "a.png")
        self.assertEqual(evaluate(pred, gt), (1, 1.))
        self.assertEqual(evaluate(pred, gt, 1), (1, 2/3))
        self.assertEqual(evaluate(pred, gt, 255), (1, 1/2))

    def test_failed_publication_restores_previous_directory(self):
        output, staged = self.root / "predictions", self.root / "stage/masks"
        output.mkdir()
        staged.mkdir(parents=True)
        name = Path("bird.png")
        Image.new("L", (2, 2), 0).save(output / name)
        Image.new("L", (2, 2), 255).save(staged / name)
        (output / "notes.txt").write_text("notes")
        rename = Path.rename

        def fail_for_new_masks(path, destination):
            if path == staged:
                raise OSError("test")
            return rename(path, destination)

        with patch.object(Path, "rename", fail_for_new_masks), self.assertRaises(OSError):
            publish_masks(staged, output, {name})
        with Image.open(output / name) as mask:
            self.assertEqual(mask.getextrema(), (0, 0))
        publish_masks(staged, output, {name})
        with Image.open(output / name) as mask:
            self.assertEqual(mask.getextrema(), (255, 255))
        self.assertEqual((output / "notes.txt").read_text(), "notes")
