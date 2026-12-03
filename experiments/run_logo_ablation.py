import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.data import (
    balance_records,
    build_logo_splits,
    iter_coco_ai_paired,
    iter_defactify_cocoai,
    summarize_records,
)
from src.eval import evaluate_binary_predictions, format_ablation_table
from src.models import (
    MLPHead,
    QwenVLFeatureExtractor,
    SAMFeatureExtractor,
    compute_centroid_scores,
)


def extract_train_and_ood_features(
    train_records,
    ood_records,
    extractor_type: str,
    model_id: str,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    train_imgs = [r.image for r in train_records]
    y_train = np.asarray([r.label for r in train_records], dtype=np.int64)
    ood_imgs = [r.image for r in ood_records]
    y_ood = np.asarray([r.label for r in ood_records], dtype=np.int64)
    ood_gens = [r.generator for r in ood_records]

    if extractor_type == "clip":
        from transformers import CLIPModel, CLIPProcessor

        processor = CLIPProcessor.from_pretrained(model_id)
        model = CLIPModel.from_pretrained(model_id).to(device)
        model.eval()

        def _run_clip(imgs):
            feats = []
            with torch.no_grad():
                for start in tqdm(range(0, len(imgs), batch_size), desc="Extracting CLIP"):
                    batch_imgs = imgs[start : start + batch_size]
                    inputs = processor(images=batch_imgs, return_tensors="pt").to(device)
                    emb = model.get_image_features(**inputs)
                    if not isinstance(emb, torch.Tensor):
                        emb = getattr(emb, "pooler_output", emb[0])
                    emb = emb / emb.norm(dim=-1, keepdim=True)
                    feats.append(emb.cpu().numpy())
            return np.concatenate(feats, axis=0)

        return _run_clip(train_imgs), y_train, _run_clip(ood_imgs), y_ood, ood_gens

    if extractor_type in {"qwen_vision", "qwen_hidden"}:
        mode = "vision" if extractor_type == "qwen_vision" else "hidden"
        ext = QwenVLFeatureExtractor(model_id=model_id, mode=mode, device=device)
        return ext.extract(train_imgs), y_train, ext.extract(ood_imgs), y_ood, ood_gens

    if extractor_type in {"sam_encoder", "sam_mask_stats"}:
        mode = "encoder" if extractor_type == "sam_encoder" else "mask_stats"
        ext = SAMFeatureExtractor(model_id=model_id, mode=mode, device=device)
        bs = min(batch_size, 2)
        return (
            ext.extract(train_imgs, batch_size=bs),
            y_train,
            ext.extract(ood_imgs, batch_size=bs),
            y_ood,
            ood_gens,
        )

    raise ValueError(f"Unknown extractor_type: {extractor_type!r}")


def train_mlp_head(
    X_train: np.ndarray,
    y_train: np.ndarray,
    loss_mode: str,
    epochs: int = 15,
    batch_size: int = 128,
    lr: float = 1e-3,
    device: str = "cuda",
    seed: int = 42,
) -> tuple[MLPHead, np.ndarray]:
    torch.manual_seed(seed)
    model = MLPHead(in_dim=X_train.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    bce_fn = nn.BCEWithLogitsLoss()

    triplet_fn = None
    miner_fn = None
    if "triplet" in loss_mode:
        from pytorch_metric_learning import losses, miners

        triplet_fn = losses.TripletMarginLoss(margin=0.2)
        miner_fn = miners.TripletMarginMiner(margin=0.2, type_of_triplets="semihard")

    ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits, embs = model(bx)

            loss = torch.tensor(0.0, device=device)
            if "bce" in loss_mode:
                loss = loss + bce_fn(logits, by)
            if triplet_fn is not None and miner_fn is not None:
                pairs = miner_fn(embs, by.long())
                loss = loss + triplet_fn(embs, by.long(), pairs)

            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        _, train_embs = model(torch.tensor(X_train, dtype=torch.float32, device=device))
    return model, train_embs.cpu().numpy()


def predict_mlp_scores(
    model: MLPHead,
    X: np.ndarray,
    train_embs: np.ndarray,
    y_train: np.ndarray,
    use_centroids: bool,
    device: str,
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits, embs = model(torch.tensor(X, dtype=torch.float32, device=device))
        if use_centroids:
            return compute_centroid_scores(train_embs, y_train, embs.cpu().numpy())
        return torch.sigmoid(logits).cpu().numpy()


def run_ablation(
    X_train_full: np.ndarray,
    y_train_full: np.ndarray,
    X_ood: np.ndarray,
    y_ood: np.ndarray,
    ood_gens: Sequence[str],
    epochs: int,
    device: str,
    seed: int,
) -> list[dict[str, object]]:
    X_tr, X_id, y_tr, y_id = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.2,
        stratify=y_train_full,
        random_state=seed,
    )

    results: list[dict[str, object]] = []

    def _record(name: str, id_scores: np.ndarray, ood_scores: np.ndarray, thr: float = 0.5) -> None:
        id_m = evaluate_binary_predictions(y_id, id_scores, threshold=thr)
        ood_m = evaluate_binary_predictions(y_ood, ood_scores, threshold=thr, generators=ood_gens)
        results.append(
            {
                "name": name,
                "id_auc": id_m["roc_auc"],
                "ood_auc": ood_m["roc_auc"],
                "ood_acc": ood_m["accuracy"],
                "ood_f1": ood_m["f1"],
                "ood_per_generator": ood_m.get("per_generator", {}),
            }
        )

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_id_s = scaler.transform(X_id)
    X_ood_s = scaler.transform(X_ood)
    lr_clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    lr_clf.fit(X_tr_s, y_tr)
    _record(
        "LinearProbe (LogReg L2)",
        lr_clf.predict_proba(X_id_s)[:, 1],
        lr_clf.predict_proba(X_ood_s)[:, 1],
    )

    svm_clf = SVC(kernel="rbf", C=1.0, probability=True, random_state=seed)
    svm_clf.fit(X_tr_s, y_tr)
    _record(
        "SVM (RBF)",
        svm_clf.predict_proba(X_id_s)[:, 1],
        svm_clf.predict_proba(X_ood_s)[:, 1],
    )

    try:
        from catboost import CatBoostClassifier

        cb = CatBoostClassifier(
            iterations=1000,
            learning_rate=0.05,
            depth=6,
            task_type="GPU" if device.startswith("cuda") else "CPU",
            random_seed=seed,
            verbose=0,
        )
        cb.fit(X_tr, y_tr, eval_set=(X_id, y_id), early_stopping_rounds=50, verbose=False)
        _record("CatBoost", cb.predict_proba(X_id)[:, 1], cb.predict_proba(X_ood)[:, 1])
    except ImportError:
        print("Warning: catboost not installed, skipping CatBoost baseline.")

    for mode, use_centroids, thr in [
        ("bce", False, 0.5),
        ("triplet", True, 0.0),
        ("bce+triplet", False, 0.5),
    ]:
        mlp, tr_embs = train_mlp_head(
            X_tr, y_tr, loss_mode=mode, epochs=epochs, device=device, seed=seed
        )
        id_scores = predict_mlp_scores(mlp, X_id, tr_embs, y_tr, use_centroids, device)
        ood_scores = predict_mlp_scores(mlp, X_ood, tr_embs, y_tr, use_centroids, device)
        _record(f"MLPHead ({mode})", id_scores, ood_scores, thr=thr)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="LOGO Cross-Generator Ablation Runner")
    parser.add_argument("--dataset", choices=["coco_ai", "defactify"], default="coco_ai")
    parser.add_argument("--holdout", nargs="+", default=["sd35", "midjourney_v6", "dalle3"])
    parser.add_argument("--max-rows", type=int, default=1500)
    parser.add_argument(
        "--extractor",
        choices=["clip", "qwen_vision", "qwen_hidden", "sam_encoder", "sam_mask_stats"],
        default="clip",
    )
    parser.add_argument("--backbone", default=None, help="Optional HF model ID override")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-json", type=Path, default=Path("logo_ablation_results.json"))
    args = parser.parse_args()

    if args.dataset == "coco_ai":
        records = list(iter_coco_ai_paired(split="train", streaming=True, max_rows=args.max_rows))
    else:
        records = list(
            iter_defactify_cocoai(split="train", streaming=True, max_samples=args.max_rows)
        )

    splits = build_logo_splits(records, holdout_generators=args.holdout)
    train_records = balance_records(splits["train"], balance_real_fake=True, seed=args.seed)
    ood_records = splits["ood_test"]
    print("Train summary (balanced):", summarize_records(train_records))
    print("OOD Test summary:", summarize_records(ood_records))

    default_models = {
        "clip": "openai/clip-vit-base-patch32",
        "qwen_vision": "Qwen/Qwen2.5-VL-3B-Instruct",
        "qwen_hidden": "Qwen/Qwen2.5-VL-3B-Instruct",
        "sam_encoder": "facebook/sam-vit-base",
        "sam_mask_stats": "facebook/sam-vit-base",
    }
    model_id = args.backbone or default_models[args.extractor]

    X_train, y_train, X_ood, y_ood, ood_gens = extract_train_and_ood_features(
        train_records, ood_records, args.extractor, model_id, args.batch_size, args.device
    )

    results = run_ablation(
        X_train, y_train, X_ood, y_ood, ood_gens, epochs=args.epochs, device=args.device, seed=args.seed
    )
    print("\n" + format_ablation_table(results))
    args.out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved detailed results to {args.out_json}")


if __name__ == "__main__":
    main()

