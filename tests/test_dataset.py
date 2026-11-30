import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from dataset import IMAGENET, BirdDataset, binary_mask, read_mask, read_rgb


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
        val_with_jitter = BirdDataset(self.root, size=3, color_jitter=0.2)
        torch.testing.assert_close(val_with_jitter[0][0], val[0][0])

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

    def test_16bit_photo_preserves_grays(self):
        path = self.root / "photo.png"
        pixels = np.array([[0, 256, 32768, 65535]], dtype=np.uint16)
        Image.fromarray(pixels).save(path)
        rgb = np.asarray(read_rgb(path))
        for channel in range(3):
            np.testing.assert_array_equal(rgb[:, :, channel], [[0, 1, 128, 255]])

    def test_duplicate_key_with_different_extension(self):
        Image.new("RGB", (2, 2)).save(self.root / "images/a/bird.1.jpg")
        with self.assertRaisesRegex(ValueError, "Два файла"):
            BirdDataset(self.root, size=3)

    def test_hidden_photo_and_macos_metadata(self):
        Image.new("L", (2, 2)).save(self.root / "images/a/._real.png")
        Image.new("L", (2, 2)).save(self.root / "gt/a/._real.png")
        (self.root / "images/a/._metadata.jpg").write_bytes(bytes.fromhex("00 05 16 07"))
        self.assertEqual(len(BirdDataset(self.root, size=3)), 4)

    def test_palette_mask_uses_first_decoded_channel(self):
        path = self.root / "palette.png"
        mask = Image.frombytes("P", (2, 1), bytes([0, 1]))
        mask.putpalette([0, 255, 255, 255, 0, 0])
        mask.save(path)
        self.assertEqual(binary_mask(read_mask(path)).tolist(), [[[False, True]]])
