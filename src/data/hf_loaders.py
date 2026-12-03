import hashlib
from typing import Callable, Iterable, Iterator, Optional, Sequence

from datasets import load_dataset
from PIL import Image

try:
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:
    _TorchDataset = object

from src.data.schema import (
    LABEL_AI,
    LABEL_REAL,
    SampleRecord,
    normalize_generator_name,
)

COCO_AI_IMAGE_COLUMNS: dict[str, tuple[int, str]] = {
    "coco_image": (LABEL_REAL, "real_coco"),
    "sd21_image": (LABEL_AI, "sd21"),
    "sdxl_image": (LABEL_AI, "sdxl"),
    "sd3_image": (LABEL_AI, "sd3"),
    "sd35_image": (LABEL_AI, "sd35"),
    "dalle_image": (LABEL_AI, "dalle3"),
    "midjourney_image": (LABEL_AI, "midjourney_v6"),
}


def _ensure_rgb(img: Image.Image) -> Image.Image:
    return img.convert("RGB") if img.mode != "RGB" else img


def _parse_defactify_label(raw_label_a: object) -> int:
    if isinstance(raw_label_a, bool):
        return int(raw_label_a)
    if isinstance(raw_label_a, int):
        return LABEL_AI if raw_label_a == 1 else LABEL_REAL
    text = str(raw_label_a).strip().lower()
    if text in {"0", "real", "human", "coco", "authentic"}:
        return LABEL_REAL
    if text in {"1", "ai", "fake", "generated", "ai-generated", "synthetic"}:
        return LABEL_AI
    raise ValueError(f"Unrecognized Label_A value: {raw_label_a!r}")


def iter_defactify_cocoai(
    split: str = "train",
    streaming: bool = True,
    max_samples: Optional[int] = None,
    generators: Optional[Sequence[str]] = None,
    hf_rows: Optional[Iterable[dict]] = None,
) -> Iterator[SampleRecord]:
    allowed = {normalize_generator_name(g) for g in generators} if generators else None
    rows = (
        hf_rows
        if hf_rows is not None
        else load_dataset(
            "Rajarshi-Roy-research/Defactify_Image_Dataset",
            split=split,
            streaming=streaming,
        )
    )

    yielded = 0
    for idx, row in enumerate(rows):
        img = row.get("Image")
        if img is None:
            continue

        label = _parse_defactify_label(row.get("Label_A"))
        raw_gen = row.get("Label_B")
        gen = (
            "real_coco"
            if label == LABEL_REAL
            else normalize_generator_name(None if raw_gen is None else str(raw_gen), is_real=False)
        )

        if allowed is not None and gen not in allowed:
            continue

        caption = row.get("Caption")
        group_key = caption if caption else f"defactify_{split}_{idx}"
        group_id = hashlib.md5(group_key.encode("utf-8")).hexdigest()[:12]

        yield SampleRecord(
            image=_ensure_rgb(img),
            label=label,
            generator=gen,
            source="defactify_cocoai",
            group_id=group_id,
            caption=caption,
        )
        yielded += 1
        if max_samples is not None and yielded >= max_samples:
            break


def iter_coco_ai_paired(
    split: str = "train",
    streaming: bool = True,
    max_rows: Optional[int] = None,
    columns: Optional[Sequence[str]] = None,
    hf_rows: Optional[Iterable[dict]] = None,
) -> Iterator[SampleRecord]:
    selected_cols = list(columns) if columns else list(COCO_AI_IMAGE_COLUMNS.keys())
    rows = (
        hf_rows
        if hf_rows is not None
        else load_dataset("NasrinImp/COCO_AI", split=split, streaming=streaming)
    )

    for row_idx, row in enumerate(rows):
        if max_rows is not None and row_idx >= max_rows:
            break

        caption = row.get("caption")
        group_id = f"cocoai_row_{row_idx}"

        for col in selected_cols:
            if col not in COCO_AI_IMAGE_COLUMNS:
                raise ValueError(f"Unknown COCO_AI column: {col!r}")
            img = row.get(col)
            if img is None:
                continue
            label, gen = COCO_AI_IMAGE_COLUMNS[col]
            yield SampleRecord(
                image=_ensure_rgb(img),
                label=label,
                generator=gen,
                source="coco_ai_vct2",
                group_id=group_id,
                caption=caption,
            )


def build_logo_splits(
    records: Iterable[SampleRecord],
    holdout_generators: Sequence[str],
    train_real_ratio: float = 0.8,
) -> dict[str, list[SampleRecord]]:
    holdout_set = {normalize_generator_name(g) for g in holdout_generators}
    splits: dict[str, list[SampleRecord]] = {"train": [], "ood_test": []}

    for rec in records:
        bucket = int(hashlib.md5(rec.group_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        is_train_group = bucket < train_real_ratio

        if rec.label == LABEL_REAL:
            target = "train" if is_train_group else "ood_test"
            splits[target].append(rec)
        else:
            if rec.generator in holdout_set:
                if not is_train_group:
                    splits["ood_test"].append(rec)
            else:
                if is_train_group:
                    splits["train"].append(rec)

    return splits


class UnifiedTorchDataset(_TorchDataset):

    def __init__(
        self,
        records: Sequence[SampleRecord],
        transform: Optional[Callable[[Image.Image], object]] = None,
    ) -> None:
        self.records = list(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, object]:
        rec = self.records[idx]
        img = self.transform(rec.image) if self.transform is not None else rec.image
        return {
            "image": img,
            "label": rec.label,
            "generator": rec.generator,
            "source": rec.source,
            "group_id": rec.group_id,
        }

