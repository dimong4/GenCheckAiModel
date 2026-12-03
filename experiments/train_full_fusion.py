import argparse
import gc
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Iterator

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from experiments.eval_manual_images import load_manual_dir
from experiments.eval_ru_generators import load_kaggle_ru_dataset
from src.data import (
    LABEL_AI,
    LABEL_REAL,
    SampleRecord,
    iter_coco_ai_paired,
    iter_defactify_cocoai,
    normalize_generator_name,
)
from src.data.degradations import apply_downscale_upscale, apply_jpeg_compression
from src.eval import evaluate_binary_predictions
from src.models import MLPHead, QwenVLFeatureExtractor, SAMFeatureExtractor


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def _augment_record(rec: SampleRecord, prob: float, rng: random.Random) -> SampleRecord:
    img = rec.image
    if max(img.size) > 768:
        img = img.copy()
        img.thumbnail((768, 768))
    if prob > 0 and rng.random() < prob:
        if rng.random() < 0.7:
            img = apply_jpeg_compression(img, quality=rng.choice([40, 60, 75, 85]))
        else:
            img = apply_downscale_upscale(img, scale=rng.choice([0.5, 0.75]))
    return replace(rec, image=img)


def extract_chunked_features(
    records: Iterable[SampleRecord],
    cache_path: Path,
    sam_ext: SAMFeatureExtractor,
    qwen_ext: QwenVLFeatureExtractor,
    chunk_size: int = 128,
    augment_prob: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        return data["X"], data["y"], data["generators"].tolist()

    rng = random.Random(seed)
    feats_all, y_all, gens_all = [], [], []
    buf: list[SampleRecord] = []

    def _flush(chunk: list[SampleRecord]) -> None:
        if not chunk:
            return
        prepped = [_augment_record(r, augment_prob, rng) for r in chunk]
        imgs = [r.image for r in prepped]
        sam_f = _l2_norm(sam_ext.extract(imgs, batch_size=2))
        qwen_f = _l2_norm(qwen_ext.extract(imgs))
        X_c = _l2_norm(np.concatenate([sam_f, qwen_f], axis=1)).astype(np.float32)
        feats_all.append(X_c)
        y_all.extend(r.label for r in prepped)
        gens_all.extend(r.generator for r in prepped)
        chunk.clear()
        gc.collect()

    for rec in records:
        buf.append(rec)
        if len(buf) >= chunk_size:
            _flush(buf)
    _flush(buf)

    X = np.concatenate(feats_all, axis=0)
    y = np.asarray(y_all, dtype=np.int64)
    gens = np.asarray(gens_all)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=X, y=y, generators=gens)
    return X, y, gens.tolist()


def stream_balanced_logo(
    sources: Iterable[Iterator[SampleRecord]],
    holdout_generators: list[str],
    max_per_generator: int,
    train_real_ratio: float = 0.8,
) -> tuple[Iterator[SampleRecord], list[SampleRecord]]:
    holdout_set = {normalize_generator_name(g) for g in holdout_generators}
    train_counts: dict[str, int] = defaultdict(int)
    ood_counts: dict[str, int] = defaultdict(int)
    ood_cap = min(max_per_generator, 200)
    ood_records: list[SampleRecord] = []

    def _train_iter() -> Iterator[SampleRecord]:
        for src in sources:
            for rec in src:
                bucket = (
                    int(hashlib.md5(rec.group_id.encode("utf-8")).hexdigest()[:8], 16)
                    / 0xFFFFFFFF
                )
                is_train_group = bucket < train_real_ratio
                if rec.label == LABEL_REAL:
                    if is_train_group:
                        if train_counts[rec.generator] < max_per_generator:
                            train_counts[rec.generator] += 1
                            yield rec
                    else:
                        if ood_counts[rec.generator] < ood_cap:
                            ood_counts[rec.generator] += 1
                            ood_records.append(rec)
                else:
                    if rec.generator in holdout_set:
                        if not is_train_group and ood_counts[rec.generator] < ood_cap:
                            ood_counts[rec.generator] += 1
                            ood_records.append(rec)
                    else:
                        if is_train_group and train_counts[rec.generator] < max_per_generator:
                            train_counts[rec.generator] += 1
                            yield rec

    return _train_iter(), ood_records


def _balance_arrays(X: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    real_idx = np.where(y == LABEL_REAL)[0]
    ai_idx = np.where(y == LABEL_AI)[0]
    n = min(len(real_idx), len(ai_idx))
    if n == 0:
        return X, y
    sel = np.concatenate(
        [rng.choice(real_idx, size=n, replace=False), rng.choice(ai_idx, size=n, replace=False)]
    )
    rng.shuffle(sel)
    return X[sel], y[sel]


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-scale SAM + Qwen3-VL Fusion Trainer")
    parser.add_argument("--qwen-model", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--defactify-max", type=int, default=42000)
    parser.add_argument("--cocoai-rows", type=int, default=10017)
    parser.add_argument("--yandex-dir", type=Path, default=None)
    parser.add_argument("--kandinsky-dir", type=Path, default=None)
    parser.add_argument("--ru-max-per-class", type=int, default=2000)
    parser.add_argument("--manual-dir", type=Path, default=Path("image"))
    parser.add_argument("--max-per-generator", type=int, default=2000)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--augment-prob", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cache-dir", type=Path, default=Path("feature_cache"))
    parser.add_argument("--out-probe", type=Path, default=Path("gencheck_fusion_probe.joblib"))
    parser.add_argument("--out-model", type=Path, default=Path("gencheck_fusion_mlp.pt"))
    parser.add_argument("--out-metrics", type=Path, default=Path("full_fusion_metrics.json"))
    args = parser.parse_args()

    train_cache = args.cache_dir / "train_fusion.npz"
    ood_cache = args.cache_dir / "ood_fusion.npz"
    man_cache = args.cache_dir / "manual_fusion.npz"

    need_extract = not (train_cache.exists() and ood_cache.exists())
    sam_ext = None
    qwen_ext = None

    if need_extract or (args.manual_dir and args.manual_dir.exists() and not man_cache.exists()):
        sam_ext = SAMFeatureExtractor(model_id="facebook/sam-vit-base", mode="encoder", device=args.device)
        qwen_ext = QwenVLFeatureExtractor(model_id=args.qwen_model, mode="vision", device=args.device)

    if train_cache.exists() and ood_cache.exists():
        print("Using existing feature caches:", train_cache, ood_cache, flush=True)
        d_tr = np.load(train_cache, allow_pickle=False)
        X_tr, y_tr = d_tr["X"], d_tr["y"]
        d_ood = np.load(ood_cache, allow_pickle=False)
        X_ood, y_ood, gens_ood = d_ood["X"], d_ood["y"], d_ood["generators"].tolist()
    else:
        sources: list[Iterator[SampleRecord]] = []
        if args.defactify_max > 0:
            sources.append(iter_defactify_cocoai(split="train", streaming=True, max_samples=args.defactify_max))
        if args.cocoai_rows > 0:
            sources.append(iter_coco_ai_paired(split="train", streaming=True, max_rows=args.cocoai_rows))
        if args.yandex_dir is not None:
            sources.append(iter(load_kaggle_ru_dataset(args.yandex_dir, "yandexart", args.ru_max_per_class, [])))
        if args.kandinsky_dir is not None:
            sources.append(iter(load_kaggle_ru_dataset(args.kandinsky_dir, "kandinsky", args.ru_max_per_class, [])))

        train_iter, ood_recs = stream_balanced_logo(
            sources,
            holdout_generators=["sd35", "midjourney_v6"],
            max_per_generator=args.max_per_generator,
        )
        assert sam_ext is not None and qwen_ext is not None
        X_tr, y_tr, gens_tr = extract_chunked_features(
            train_iter, train_cache, sam_ext, qwen_ext, args.chunk_size, args.augment_prob, args.seed
        )
        print(f"Extracted train: {len(y_tr)} samples (real={int((y_tr == 0).sum())}, ai={int((y_tr == 1).sum())})", flush=True)
        X_ood, y_ood, gens_ood = extract_chunked_features(
            ood_recs, ood_cache, sam_ext, qwen_ext, args.chunk_size, 0.0, args.seed
        )
        del ood_recs
        gc.collect()

    X_tr, y_tr = _balance_arrays(X_tr, y_tr, args.seed)
    print(f"Balanced train: {len(y_tr)} samples (real={int((y_tr == 0).sum())}, ai={int((y_tr == 1).sum())})", flush=True)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    lr_clf = LogisticRegression(max_iter=1000, C=1.0, random_state=args.seed).fit(X_tr_s, y_tr)
    joblib.dump(
        {
            "scaler": scaler,
            "classifier": lr_clf,
            "sam_model": "facebook/sam-vit-base",
            "qwen_model": args.qwen_model,
            "in_dim": int(X_tr.shape[1]),
        },
        args.out_probe,
    )
    print(f"Saved LinearProbe weights to {args.out_probe}")

    torch.manual_seed(args.seed)
    model = MLPHead(in_dim=X_tr.shape[1], hidden_dim=512, emb_dim=128, dropout=0.3).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr, dtype=torch.float32)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    model.train()
    for _ in range(args.epochs):
        for bx, by in loader:
            bx, by = bx.to(args.device), by.to(args.device)
            optimizer.zero_grad()
            logits, _ = model(bx)
            loss = loss_fn(logits, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        mlp_ood_scores = torch.sigmoid(model(torch.tensor(X_ood, device=args.device))[0]).cpu().numpy()
    lr_ood_scores = lr_clf.predict_proba(scaler.transform(X_ood))[:, 1]

    ood_metrics = {
        "LinearProbe": evaluate_binary_predictions(y_ood, lr_ood_scores, 0.5, gens_ood),
        "MLPHead": evaluate_binary_predictions(y_ood, mlp_ood_scores, 0.5, gens_ood),
    }
    print("\nOOD Val Metrics:", json.dumps(ood_metrics, indent=2))

    manual_metrics = {}
    per_image = []
    if args.manual_dir is not None and args.manual_dir.exists():
        man_recs = load_manual_dir(args.manual_dir)
        if man_cache.exists():
            d_man = np.load(man_cache, allow_pickle=False)
            X_man, y_man, gens_man = d_man["X"], d_man["y"], d_man["generators"].tolist()
        else:
            assert sam_ext is not None and qwen_ext is not None
            X_man, y_man, gens_man = extract_chunked_features(
                man_recs, man_cache, sam_ext, qwen_ext, args.chunk_size, 0.0, args.seed
            )

        with torch.no_grad():
            mlp_man = torch.sigmoid(model(torch.tensor(X_man, device=args.device))[0]).cpu().numpy()
        lr_man = lr_clf.predict_proba(scaler.transform(X_man))[:, 1]

        for name, sc in [("LinearProbe", lr_man), ("MLPHead", mlp_man)]:
            m = evaluate_binary_predictions(y_man, sc, 0.5, gens_man)
            real_mask = y_man == 0
            m["real_acc"] = round(float(np.mean(sc[real_mask] < 0.5)), 4) if np.any(real_mask) else float("nan")
            manual_metrics[name] = m

        print("\nManual image/ Metrics:", json.dumps(manual_metrics, indent=2))
        print("\n| File | True | LinearProbe | MLPHead |")
        print("|---|---|---:|---:|")
        for idx, rec in enumerate(man_recs):
            fname = rec.group_id.split("_", 3)[-1]
            print(f"| {fname} | {rec.generator} ({'AI' if rec.label == 1 else 'Real'}) | {lr_man[idx]:.3f} | {mlp_man[idx]:.3f} |")
            per_image.append(
                {"file": fname, "label": int(rec.label), "generator": rec.generator, "lr": round(float(lr_man[idx]), 4), "mlp": round(float(mlp_man[idx]), 4)}
            )

    torch.save({"state_dict": model.state_dict(), "in_dim": X_tr.shape[1], "qwen_model": args.qwen_model}, args.out_model)
    args.out_metrics.write_text(
        json.dumps({"ood_val": ood_metrics, "manual_image": manual_metrics, "per_image": per_image}, indent=2)
    )


if __name__ == "__main__":
    main()

