import math
import unittest

import torch

from metrics import image_iou, predict_mask
from model import UNet
from train import bce_dice, validate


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
