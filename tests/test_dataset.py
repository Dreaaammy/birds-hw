import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from dataset import BirdDataset, IMAGENET


class DatasetTest(unittest.TestCase):
    def test_paths_channels_flip_and_mask_threshold(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            gray = np.array([[0, 128, 127], [51, 204, 255]], dtype=np.uint8)
            rgb_mask = np.stack([gray, 255 - gray, 255 - gray], axis=-1)
            for bird, extension in [("a", "png"), ("b", "jpeg"), ("c", "jpg")]:
                for part in ["images", "gt"]:
                    (root / part / bird).mkdir(parents=True)
                Image.fromarray(gray).save(root / "images" / bird / f"bird.1.{extension}")
                Image.fromarray(rgb_mask).save(root / "gt" / bird / "bird.1.png")

            val = BirdDataset(root, size=3)
            self.assertEqual(len(val), 3)
            expected = torch.tensor([[False, True, False], [False, True, True]])
            self.assertTrue(torch.equal(val[0][1][0], expected))

            # Отражение должно переместить и яркий пиксель, и маску.
            train = BirdDataset(root, size=3, training=True, flip_prob=1)
            image, mask = train[0]
            plain_image, plain_mask = BirdDataset(root, size=3, training=True)[0]
            torch.testing.assert_close(image, plain_image.flip(-1))
            self.assertTrue(torch.equal(mask, plain_mask.flip(-1)))
            self.assertEqual(image.shape, (3, 3, 3))
            for k in range(3):
                self.assertAlmostEqual(float(image[k, -1, 0]) * IMAGENET.std[k] + IMAGENET.mean[k], 1.)

            color = BirdDataset(root, size=3, training=True, flip_prob=1, color_jitter=0.2)
            with patch("dataset.random.uniform", side_effect=[0.8, 1.2]):
                changed, same_mask = color[0]
            self.assertFalse(torch.equal(changed, image))
            self.assertTrue(torch.equal(same_mask, mask))
            torch.testing.assert_close(BirdDataset(root, size=3, color_jitter=0.2)[0][0], val[0][0])

            (root / "gt" / "b" / "bird.1.png").unlink()
            with self.assertRaisesRegex(ValueError, "Файл без пары"):
                BirdDataset(root, size=3)
