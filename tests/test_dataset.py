import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from dataset import BirdDataset, IMAGENET, binary_mask, read_mask


class DatasetTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        gray = np.array([[0, 128, 127], [51, 204, 255]], dtype=np.uint8)
        rgb_mask = np.stack([gray, 255 - gray, 255 - gray], axis=-1)
        for bird, ext in [("a", "png"), ("b", "jpeg"), ("c", "jpg")]:
            for part in ["images", "gt"]:
                (self.root / part / bird).mkdir(parents=True)
            Image.fromarray(gray).save(self.root / "images" / bird / f"bird.1.{ext}")
            Image.fromarray(rgb_mask).save(self.root / "gt" / bird / "bird.1.png")

    def test_pairing_and_first_mask_channel(self):
        dataset = BirdDataset(self.root, size=3)
        self.assertEqual(len(dataset), 3)
        image, mask = dataset[0]
        expected = torch.tensor([[False, True, False], [False, True, True]])
        torch.testing.assert_close(mask[0], expected)
        self.assertEqual(image.shape, (3, 3, 3))
        for k in range(3):
            self.assertAlmostEqual(float(image[k, -1, -1]) * IMAGENET.std[k] + IMAGENET.mean[k], 1.)

    def test_training_transforms(self):
        plain = BirdDataset(self.root, size=3, training=True)
        flipped = BirdDataset(self.root, size=3, training=True, flip_prob=1)
        color = BirdDataset(self.root, size=3, training=True, flip_prob=1, color_jitter=0.2)

        original, target = plain[0]
        image, mask = flipped[0]
        torch.testing.assert_close(image, original.flip(-1))
        torch.testing.assert_close(mask, target.flip(-1))
        with patch("dataset.random.uniform", side_effect=[0.8, 1.2]):
            changed, same_mask = color[0]
        self.assertFalse(torch.equal(changed, image))
        torch.testing.assert_close(same_mask, mask)

        val = BirdDataset(self.root, size=3)
        torch.testing.assert_close(BirdDataset(self.root, size=3, color_jitter=0.2)[0][0], val[0][0])

    def test_missing_pair(self):
        (self.root / "gt/b/bird.1.png").unlink()
        with self.assertRaisesRegex(ValueError, "Файл без пары"):
            BirdDataset(self.root, size=3)

    def test_16bit_mask_keeps_original_values(self):
        path = self.root / "gray16.png"
        Image.fromarray(np.array([[127, 128, 255, 256]], dtype=np.uint16)).save(path)
        mask = read_mask(path)
        self.assertEqual(mask.getpixel((3, 0)), 256)
        torch.testing.assert_close(binary_mask(mask), torch.tensor([[[False, True, True, True]]]))
