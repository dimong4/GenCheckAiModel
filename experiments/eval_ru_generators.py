import argparse
import gc
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from experiments.run_logo_ablation import predict_mlp_scores, train_mlp_head
from src.data import (
    LABEL_AI,
    LABEL_REAL,
    SampleRecord,
    balance_records,
    build_logo_splits,
    iter_coco_ai_paired,
    iter_image_folder,
    summarize_records,
)
from src.eval import evaluate_binary_predictions
from src.models import QwenVLFeatureExtractor, SAMFeatureExtractor


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def _find_class_dirs(root: Path) -> tuple[list[Path], list[Path]]:
    ai_dirs, real_dirs = [], []
    for p in sorted(root.rglob("*")):
        if not p.is_dir():
            continue
        name = p.name.lower()
        if name in {"ai", "fake", "generated"}:
            ai_dirs.append(p)
        elif name in {"real", "nature", "human"}:
            real_dirs.append(p)
    return ai_dirs, real_dirs


def load_kaggle_ru_dataset(
    root_dir: Optional[Path],
    generator_name: str,
    max_per_class: int,
    fallback_real_records: list[SampleRecord],
) -> list[SampleRecord]:
    if root_dir is None or not root_dir.exists():
        return []

    ai_dirs, real_dirs = _find_class_dirs(root_dir)
    if not ai_dirs:
        ai_dirs = [root_dir]

    ai_recs: list[SampleRecord] = []
    for d in ai_dirs:
        if len(ai_recs) >= max_per_class:
            break
        need = max_per_class - len(ai_recs)
        ai_recs.extend(
            iter_image_folder(
                d, label=LABEL_AI, generator=generator_name, source=f"kaggle_{generator_name}", max_samples=need
            )
        )

    real_recs: list[SampleRecord] = []
    for d in real_dirs:
        if len(real_recs) >= len(ai_recs):
            break
        need = len(ai_recs) - len(real_recs)
        real_recs.extend(
            iter_image_folder(
                d,
                label=LABEL_REAL,
                generator=f"real_{generator_name}",
                source=f"kaggle_{generator_name}",
                max_samples=need,
            )
        )

    if not real_recs:
        real_recs = fallback_real_records[: len(ai_recs)]

    return ai_recs + real_recs


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot eval on YandexART & Kandinsky")
    parser.add_argument("--yandex-dir", type=Path, default=None)
    parser.add_argument("--kandinsky-dir", type=Path, default=None)
    parser.add_argument("--train-rows", type=int, default=250)
    parser.add_argument("--eval-per-gen", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-qwen", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-json", type=Path, default=Path("ru_generators_eval.json"))
    args = parser.parse_args()

    coco_records = list(
        iter_coco_ai_paired(split="train", streaming=True, max_rows=args.train_rows)
    )
    splits = build_logo_splits(coco_records, holdout_generators=["sd35", "midjourney_v6", "dalle3"])
    train_recs = balance_records(splits["train"], balance_real_fake=True, seed=args.seed)
    fallback_real = [r for r in splits["ood_test"] if r.label == LABEL_REAL]

    eval_datasets: dict[str, list[SampleRecord]] = {
        "cocoai_ood": splits["ood_test"],
    }
    if args.yandex_dir is not None:
        ya_recs = load_kaggle_ru_dataset(
            args.yandex_dir, "yandexart", args.eval_per_gen, fallback_real
        )
        if ya_recs:
            eval_datasets["yandexart"] = ya_recs
    if args.kandinsky_dir is not None:
        ka_recs = load_kaggle_ru_dataset(
            args.kandinsky_dir, "kandinsky", args.eval_per_gen, fallback_real
        )
        if ka_recs:
            eval_datasets["kandinsky"] = ka_recs

    print("Train:", summarize_records(train_recs))
    for k, v in eval_datasets.items():
        print(f"Eval [{k}]:", summarize_records(v))

    y_tr = np.asarray([r.label for r in train_recs], dtype=np.int64)
    tr_imgs = [r.image for r in train_recs]

    sam_ext = SAMFeatureExtractor(model_id="facebook/sam-vit-base", mode="encoder", device=args.device)
    sam_tr = sam_ext.extract(tr_imgs, batch_size=2)
    sam_eval = {
        k: (
            sam_ext.extract([r.image for r in recs], batch_size=2),
            np.asarray([r.label for r in recs], dtype=np.int64),
            [r.generator for r in recs],
        )
        for k, recs in eval_datasets.items()
    }
    del sam_ext
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    feature_sets: dict[str, tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray, list[str]]]]] = {
        "sam_encoder": (sam_tr, sam_eval)
    }

    if not args.skip_qwen:
        qwen_ext = QwenVLFeatureExtractor(
            model_id="Qwen/Qwen2.5-VL-3B-Instruct", mode="vision", device=args.device
        )
        qwen_tr = qwen_ext.extract(tr_imgs)
        qwen_eval = {
            k: (
                qwen_ext.extract([r.image for r in recs]),
                sam_eval[k][1],
                sam_eval[k][2],
            )
            for k, recs in eval_datasets.items()
        }
        del qwen_ext
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        feature_sets["qwen_vision"] = (qwen_tr, qwen_eval)
        fusion_tr = _l2_norm(np.concatenate([_l2_norm(sam_tr), _l2_norm(qwen_tr)], axis=1))
        fusion_eval = {
            k: (
                _l2_norm(np.concatenate([_l2_norm(sam_eval[k][0]), _l2_norm(qwen_eval[k][0])], axis=1)),
                sam_eval[k][1],
                sam_eval[k][2],
            )
            for k in eval_datasets
        }
        feature_sets["fusion_sam_qwen"] = (fusion_tr, fusion_eval)

    results: list[dict[str, object]] = []
    for fset_name, (X_tr, eval_map) in feature_sets.items():
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)

        lr = LogisticRegression(max_iter=1000, C=1.0, random_state=args.seed)
        lr.fit(X_tr_s, y_tr)

        svm = SVC(kernel="rbf", C=1.0, probability=True, random_state=args.seed)
        svm.fit(X_tr_s, y_tr)

        mlp, _ = train_mlp_head(
            X_tr, y_tr, loss_mode="bce", epochs=args.epochs, batch_size=32, lr=1e-3, device=args.device, seed=args.seed
        )

        for eval_name, (X_ev, y_ev, gens_ev) in eval_map.items():
            X_ev_s = scaler.transform(X_ev)
            for clf_name, scores in [
                ("LinearProbe", lr.predict_proba(X_ev_s)[:, 1]),
                ("SVM (RBF)", svm.predict_proba(X_ev_s)[:, 1]),
                ("MLPHead (bce)", predict_mlp_scores(mlp, X_ev, X_tr, y_tr, False, args.device)),
            ]:
                m = evaluate_binary_predictions(y_ev, scores, threshold=0.5, generators=gens_ev)
                results.append(
                    {
                        "feature_set": fset_name,
                        "classifier": clf_name,
                        "eval_dataset": eval_name,
                        "roc_auc": m["roc_auc"],
                        "accuracy": m["accuracy"],
                        "f1": m["f1"],
                        "per_generator": m.get("per_generator", {}),
                    }
                )

    print("\n| Feature Set | Classifier | Eval Dataset | ROC-AUC | Accuracy | F1 |")
    print("|---|---|---|---:|---:|---:|")
    for r in results:
        print(
            f"| {r['feature_set']} | {r['classifier']} | {r['eval_dataset']} | "
            f"{float(r['roc_auc']):.4f} | {float(r['accuracy']):.4f} | {float(r['f1']):.4f} |"
        )

    args.out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {args.out_json}")


if __name__ == "__main__":
    main()

