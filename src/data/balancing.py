import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

from PIL import Image

from src.data.schema import (
    LABEL_AI,
    LABEL_REAL,
    SampleRecord,
    normalize_generator_name,
)

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def iter_image_folder(
    root_dir: str | Path,
    label: int,
    generator: str,
    source: str = "custom_local",
    max_samples: Optional[int] = None,
) -> Iterator[SampleRecord]:
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    canonical_gen = normalize_generator_name(generator, is_real=(label == LABEL_REAL))
    paths = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )

    yielded = 0
    for path in paths:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        rel = path.relative_to(root).as_posix()
        yield SampleRecord(
            image=rgb,
            label=label,
            generator=canonical_gen,
            source=source,
            group_id=f"{source}_{canonical_gen}_{rel}",
            caption=None,
        )
        yielded += 1
        if max_samples is not None and yielded >= max_samples:
            break


def balance_records(
    records: Iterable[SampleRecord],
    max_per_generator: Optional[int] = None,
    balance_real_fake: bool = True,
    seed: int = 42,
) -> list[SampleRecord]:
    rng = random.Random(seed)
    real_by_gen: dict[str, list[SampleRecord]] = defaultdict(list)
    ai_by_gen: dict[str, list[SampleRecord]] = defaultdict(list)

    for rec in records:
        if rec.label == LABEL_REAL:
            real_by_gen[rec.generator].append(rec)
        else:
            ai_by_gen[rec.generator].append(rec)

    selected_ai: list[SampleRecord] = []
    if ai_by_gen:
        cap = (
            max_per_generator
            if max_per_generator is not None
            else min(len(v) for v in ai_by_gen.values())
        )
        for gen in sorted(ai_by_gen):
            bucket = list(ai_by_gen[gen])
            rng.shuffle(bucket)
            selected_ai.extend(bucket[:cap])

    all_real: list[SampleRecord] = []
    for gen in sorted(real_by_gen):
        bucket = list(real_by_gen[gen])
        rng.shuffle(bucket)
        all_real.extend(bucket)

    if balance_real_fake and selected_ai and all_real:
        target_real = len(selected_ai)
        if len(all_real) > target_real:
            selected_real: list[SampleRecord] = []
            real_gens = sorted(real_by_gen)
            per_real_gen = max(1, target_real // len(real_gens))
            remainder: list[SampleRecord] = []
            for gen in real_gens:
                bucket = list(real_by_gen[gen])
                rng.shuffle(bucket)
                selected_real.extend(bucket[:per_real_gen])
                remainder.extend(bucket[per_real_gen:])
            if len(selected_real) < target_real:
                rng.shuffle(remainder)
                selected_real.extend(remainder[: target_real - len(selected_real)])
            all_real = selected_real[:target_real]
        elif len(all_real) < target_real:
            rng.shuffle(selected_ai)
            selected_ai = selected_ai[: len(all_real)]

    combined = all_real + selected_ai
    rng.shuffle(combined)
    return combined


def summarize_records(records: Sequence[SampleRecord]) -> dict[str, dict[str, int]]:
    by_label = {"real": 0, "ai": 0}
    by_generator: dict[str, int] = defaultdict(int)
    by_source: dict[str, int] = defaultdict(int)

    for rec in records:
        if rec.label == LABEL_REAL:
            by_label["real"] += 1
        elif rec.label == LABEL_AI:
            by_label["ai"] += 1
        by_generator[rec.generator] += 1
        by_source[rec.source] += 1

    return {
        "by_label": by_label,
        "by_generator": dict(sorted(by_generator.items())),
        "by_source": dict(sorted(by_source.items())),
    }

