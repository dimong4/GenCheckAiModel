"""Unit tests for unified MS COCOAI loaders and leak-free LOGO splits."""

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.data import (
    LABEL_AI,
    LABEL_REAL,
    UnifiedTorchDataset,
    balance_records,
    build_logo_splits,
    iter_coco_ai_paired,
    iter_defactify_cocoai,
    iter_image_folder,
    normalize_generator_name,
    summarize_records,
)


def _dummy_img(color: tuple[int, int, int] = (128, 128, 128)) -> Image.Image:
    return Image.new("RGB", (64, 64), color=color)


class TestDataPipeline(unittest.TestCase):
    def test_generator_normalization(self) -> None:
        self.assertEqual(normalize_generator_name("Stable Diffusion 3.5"), "sd35")
        self.assertEqual(normalize_generator_name("DALL-E 3"), "dalle3")
        self.assertEqual(normalize_generator_name("Midjourney v6"), "midjourney_v6")
        self.assertEqual(normalize_generator_name("coco", is_real=True), "real_coco")

    def test_iter_defactify_cocoai(self) -> None:
        mock_rows = [
            {"Caption": "a cat", "Image": _dummy_img(), "Label_A": 0, "Label_B": "Human"},
            {"Caption": "a cat", "Image": _dummy_img(), "Label_A": 1, "Label_B": "SDXL"},
            {"Caption": "a dog", "Image": _dummy_img(), "Label_A": "AI", "Label_B": "DALL-E 3"},
        ]
        records = list(iter_defactify_cocoai(hf_rows=mock_rows))
        self.assertEqual(len(records), 3)
        self.assertEqual(records[0].label, LABEL_REAL)
        self.assertEqual(records[0].generator, "real_coco")
        self.assertEqual(records[1].label, LABEL_AI)
        self.assertEqual(records[1].generator, "sdxl")
        self.assertEqual(records[2].generator, "dalle3")

    def test_iter_coco_ai_paired_and_logo_split(self) -> None:
        mock_rows = [
            {
                "caption": f"prompt {i}",
                "coco_image": _dummy_img((i, 0, 0)),
                "sd21_image": _dummy_img((0, i, 0)),
                "sdxl_image": _dummy_img((0, 0, i)),
                "sd35_image": _dummy_img((i, i, 0)),
                "midjourney_image": _dummy_img((0, i, i)),
            }
            for i in range(40)
        ]
        records = list(
            iter_coco_ai_paired(
                columns=["coco_image", "sd21_image", "sdxl_image", "sd35_image", "midjourney_image"],
                hf_rows=mock_rows,
            )
        )
        self.assertEqual(len(records), 40 * 5)

        splits = build_logo_splits(
            records,
            holdout_generators=["sd35", "midjourney_v6"],
            train_real_ratio=0.75,
        )
        train_gens = {r.generator for r in splits["train"] if r.label == LABEL_AI}
        test_gens = {r.generator for r in splits["ood_test"] if r.label == LABEL_AI}
        self.assertEqual(train_gens, {"sd21", "sdxl"})
        self.assertEqual(test_gens, {"sd35", "midjourney_v6"})

        train_groups = {r.group_id for r in splits["train"]}
        test_groups = {r.group_id for r in splits["ood_test"]}
        self.assertTrue(train_groups.isdisjoint(test_groups))

        ds = UnifiedTorchDataset(splits["train"])
        item = ds[0]
        self.assertIn("image", item)
        self.assertIn("label", item)

    def test_iter_image_folder_and_balance_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kand_dir = Path(tmp) / "kandinsky"
            real_dir = Path(tmp) / "imagenet"
            kand_dir.mkdir()
            real_dir.mkdir()
            for i in range(5):
                _dummy_img((i, 0, 0)).save(kand_dir / f"k_{i}.png")
            for i in range(20):
                _dummy_img((0, i, 0)).save(real_dir / f"r_{i}.jpg")

            kand_recs = list(iter_image_folder(kand_dir, label=LABEL_AI, generator="kandinsky_3", source="custom_ru"))
            real_recs = list(iter_image_folder(real_dir, label=LABEL_REAL, generator="imagenet", source="imagenet"))
            sdxl_recs = list(
                iter_defactify_cocoai(
                    hf_rows=[
                        {"Caption": f"c{i}", "Image": _dummy_img(), "Label_A": 1, "Label_B": "SDXL"}
                        for i in range(15)
                    ]
                )
            )

            balanced = balance_records(
                kand_recs + real_recs + sdxl_recs,
                max_per_generator=5,
                balance_real_fake=True,
                seed=42,
            )
            stats = summarize_records(balanced)
            self.assertEqual(stats["by_label"]["real"], 10)
            self.assertEqual(stats["by_label"]["ai"], 10)
            self.assertEqual(stats["by_generator"]["kandinsky_3"], 5)
            self.assertEqual(stats["by_generator"]["sdxl"], 5)


if __name__ == "__main__":
    unittest.main()
