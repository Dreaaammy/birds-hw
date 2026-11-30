import hashlib
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from metrics import image_iou, predict_mask
from model import UNet
from train import bce_dice, initial_model, training_config, validate


class ModelTest(unittest.TestCase):
    def test_bce_dice(self):
        logits = torch.zeros(2, 1, 1, 2, requires_grad=True)
        target = torch.tensor([0., 0., 1., 1.]).reshape_as(logits)
        loss = bce_dice(logits, target)
        # При вероятности 0,5 Dice равен 1/2 на пустой маске и 3/4 на полной.
        expected = (math.log(2) + 1 - (1/2 + 3/4) / 2) / 2
        self.assertAlmostEqual(loss.item(), expected)
        loss.backward()
        self.assertTrue(torch.all(logits.grad[0] > 0))
        self.assertTrue(torch.all(logits.grad[1] < 0))

    def test_unet_shape_and_gradients(self):
        model = UNet(pretrained=False)
        output = model(torch.randn(2, 3, 67, 95))
        self.assertEqual(output.shape, (2, 1, 67, 95))
        output.mean().backward()
        for layer in [model.encoder.conv1, model.up4.convs[0], model.head]:
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    def test_iou_and_validation_average(self):
        empty = torch.zeros(1, 2, 2, dtype=torch.bool)
        a = torch.tensor([[[True, True], [False, False]]])
        b = torch.tensor([[[True, False], [True, False]]])
        self.assertEqual(image_iou(empty, empty), 1)
        self.assertEqual(image_iou(a, empty), 0)
        self.assertEqual(image_iou(empty, a), 0)
        self.assertEqual(image_iou(a, b), 1 / 3)

        logits = torch.where(a, 1., -1.)
        self.assertTrue(torch.equal(predict_mask(logits, (2, 2)), a))
        samples = [(logits, b), (logits, empty), (-torch.ones_like(logits), empty)]
        loader = torch.utils.data.DataLoader(samples, batch_size=2)
        self.assertAlmostEqual(validate(torch.nn.Identity(), loader, "cpu"), (1 / 3 + 0 + 1) / 3)

    def test_invalid_training_config(self):
        cfg = dict(seed=42, size=32, batch_size=2, epochs=1, workers=0, pretrained=False,
                   flip_prob=0.5, encoder_lr=1e-4, decoder_lr=1e-3, weight_decay=0)
        self.assertEqual(training_config(cfg), cfg | {"loss": "bce", "color_jitter": 0.0})
        for change, error in [({"epochs": 0}, "epochs"), ({"colour_jitter": 0.2}, "colour_jitter"),
                              ({"flip_prob": 2}, "flip_prob"), ({"loss": "dice"}, "loss")]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                training_config(cfg | change)

    def test_threshold_before_or_after_resize(self):
        logit = torch.tensor([[[-0.1, 10.0]]])
        normal = predict_mask(logit, (1, 3))
        early = predict_mask(logit, (1, 3), threshold_first=True)
        self.assertEqual(normal.tolist(), [[[False, True, True]]])
        self.assertEqual(early.tolist(), [[[False, False, True]]])
        self.assertTrue(predict_mask(torch.zeros(1, 1, 1), (1, 1)).item())

    def test_warm_start_uses_exact_weights_and_parent_epoch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "parent.pt"
            parent = torch.nn.Linear(2, 1)
            torch.save({"model": parent.state_dict(), "epoch": 3}, path)
            cfg = {"epochs": 5, "init_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            with patch("train.UNet", return_value=torch.nn.Linear(2, 1)) as build:
                model, epoch = initial_model(cfg, path)
                build.assert_called_once_with(pretrained=False)
            self.assertEqual(epoch, 3)
            torch.testing.assert_close(model.weight, parent.weight)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                initial_model(cfg | {"init_sha256": "wrong"}, path)
            with self.assertRaisesRegex(ValueError, "--init-weights"):
                initial_model(cfg, None)
            with self.assertRaisesRegex(ValueError, "число эпох"):
                initial_model(cfg | {"epochs": 3}, path)
