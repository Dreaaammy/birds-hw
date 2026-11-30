import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from benchmark import measure


class BenchmarkTest(unittest.TestCase):
    def test_full_passes_warmup_and_order(self):
        mask = torch.ones(1, 1, 1, dtype=torch.bool)
        loader = DataLoader([(i, mask) for i in range(3)], batch_size=2)
        calls = []

        def timed(name, batch, sizes, device):
            calls.append((name, batch.tolist()))
            elapsed = len(batch) * (0.002 if name == "plain" else 0.001)
            return [mask] * len(batch), elapsed

        with (patch("benchmark.infer_masks") as warmup,
              patch("benchmark.timed_masks", side_effect=timed)):
            result = measure({"plain": "plain", "fast": "fast"}, loader, "cpu", warmup=1, repeats=2)

        self.assertEqual(warmup.call_count, 4)  # Два размера батча × два режима.
        self.assertEqual(calls, [
            ("plain", [0, 1]), ("fast", [0, 1]), ("fast", [2]), ("plain", [2]),
            ("fast", [0, 1]), ("plain", [0, 1]), ("plain", [2]), ("fast", [2]),
        ])
        self.assertEqual(result["plain"]["passes_ms_per_image"], [2., 2.])
        self.assertEqual(result["fast"]["passes_ms_per_image"], [1., 1.])
        self.assertEqual(result["plain"]["mean_iou"], 1.)
