"""Unit tests for image degradation utilities."""

import unittest

from PIL import Image

from src.data import LABEL_AI, SampleRecord
from src.data.degradations import (
    apply_downscale_upscale,
    apply_gaussian_blur,
    apply_jpeg_compression,
    degrade_records,
)


class TestDegradations(unittest.TestCase):
    def test_degradations_preserve_size_and_metadata(self) -> None:
        img = Image.new("RGB", (64, 64), color=(120, 80, 200))
        j = apply_jpeg_compression(img, quality=30)
        b = apply_gaussian_blur(img, radius=1.5)
        r = apply_downscale_upscale(img, scale=0.5)
        self.assertEqual(j.size, (64, 64))
        self.assertEqual(b.size, (64, 64))
        self.assertEqual(r.size, (64, 64))

        rec = SampleRecord(
            image=img,
            label=LABEL_AI,
            generator="sd35",
            source="coco_ai_vct2",
            group_id="g1",
            caption="test",
        )
        degraded = degrade_records([rec], mode="jpeg", param=50)
        self.assertEqual(len(degraded), 1)
        self.assertEqual(degraded[0].generator, "sd35")
        self.assertEqual(degraded[0].group_id, "g1")


if __name__ == "__main__":
    unittest.main()

