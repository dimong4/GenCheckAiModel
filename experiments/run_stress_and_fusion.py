import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from experiments.run_logo_ablation import predict_mlp_scores, train_mlp_head
from src.data import balance_records, build_logo_splits, iter_coco_ai_paired, summarize_records
from src.data.degradations import degrade_records
from src.eval import evaluate_binary_predictions
from src.models import QwenVLFeatureExtractor, SAMFeatureExtractor


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def _eval_models(
    name_prefix: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    eval_sets: dict[str, tuple[np.ndarray, np.ndarray, list[str]]],
    epochs: int,
    device: str,
    seed: int,
) -> list[dict[str, object]]:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)

    lr = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    lr.fit(X_tr_s, y_tr)

    svm = SVC(kernel="rbf", C=1.0, probability=True, random_state=seed)
    svm.fit(X_tr_s, y_tr)

    mlp, _ = train_mlp_head(
        X_tr, y_tr, loss_mode="bce", epochs=epochs, batch_size=32, lr=1e-3, device=device, seed=seed
    )

    rows: list[dict[str, object]] = []
    for cond_name, (X_ev, y_ev, gens_ev) in eval_sets.items():
        X_ev_s = scaler.transform(X_ev)
        for clf_name, scores in [
            ("LinearProbe", lr.predict_proba(X_ev_s)[:, 1]),
            ("SVM (RBF)", svm.predict_proba(X_ev_s)[:, 1]),
            ("MLPHead (bce)", predict_mlp_scores(mlp, X_ev, X_tr, y_tr, False, device)),
        ]:
            m = evaluate_binary_predictions(y_ev, scores, threshold=0.5, generators=gens_ev)
            rows.append(
                {
                    "feature_set": name_prefix,
                    "classifier": clf_name,
                    "condition": cond_name,
                    "ood_auc": m["roc_auc"],
                    "ood_acc": m["accuracy"],
                    "ood_f1": m["f1"],
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="SAM + Qwen2.5-VL Stress Test & Fusion")
    parser.add_argument("--holdout", nargs="+", default=["sd35", "midjourney_v6", "dalle3"])
    parser.add_argument("--max-rows", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-secondary", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-json", type=Path, default=Path("stress_and_fusion_results.json"))
    args = parser.parse_args()

    records = list(iter_coco_ai_paired(split="train", streaming=True, max_rows=args.max_rows))
    splits = build_logo_splits(records, holdout_generators=args.holdout)
    train_records = balance_records(splits["train"], balance_real_fake=True, seed=args.seed)
    ood_clean = splits["ood_test"]
    print("Train:", summarize_records(train_records))
    print("OOD Clean:", summarize_records(ood_clean))

    degraded_sets = {
        "clean": ood_clean,
        "jpeg_q75": degrade_records(ood_clean, "jpeg", 75),
        "jpeg_q50": degrade_records(ood_clean, "jpeg", 50),
        "jpeg_q30": degrade_records(ood_clean, "jpeg", 30),
        "blur_1.5": degrade_records(ood_clean, "blur", 1.5),
    }

    y_tr = np.asarray([r.label for r in train_records], dtype=np.int64)
    train_imgs = [r.image for r in train_records]

    sam_ext = SAMFeatureExtractor(model_id="facebook/sam-vit-base", mode="encoder", device=args.device)
    sam_tr = sam_ext.extract(train_imgs, batch_size=2)
    sam_eval = {}
    for cond, recs in degraded_sets.items():
        sam_eval[cond] = (
            sam_ext.extract([r.image for r in recs], batch_size=2),
            np.asarray([r.label for r in recs], dtype=np.int64),
            [r.generator for r in recs],
        )
    del sam_ext
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    qwen_ext = QwenVLFeatureExtractor(
        model_id="Qwen/Qwen2.5-VL-3B-Instruct", mode="vision", device=args.device
    )
    qwen_tr = qwen_ext.extract(train_imgs)
    qwen_eval = {}
    for cond, recs in degraded_sets.items():
        qwen_eval[cond] = (
            qwen_ext.extract([r.image for r in recs]),
            np.asarray([r.label for r in recs], dtype=np.int64),
            [r.generator for r in recs],
        )
    del qwen_ext
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    fusion_tr = _l2_norm(np.concatenate([_l2_norm(sam_tr), _l2_norm(qwen_tr)], axis=1))
    fusion_eval = {
        cond: (
            _l2_norm(np.concatenate([_l2_norm(sam_eval[cond][0]), _l2_norm(qwen_eval[cond][0])], axis=1)),
            sam_eval[cond][1],
            sam_eval[cond][2],
        )
        for cond in degraded_sets
    }

    all_rows: list[dict[str, object]] = []
    all_rows.extend(_eval_models("sam_encoder", sam_tr, y_tr, sam_eval, args.epochs, args.device, args.seed))
    all_rows.extend(_eval_models("qwen_vision", qwen_tr, y_tr, qwen_eval, args.epochs, args.device, args.seed))
    all_rows.extend(_eval_models("fusion_sam_qwen", fusion_tr, y_tr, fusion_eval, args.epochs, args.device, args.seed))

    if args.include_secondary:
        sam_m_ext = SAMFeatureExtractor(model_id="facebook/sam-vit-base", mode="mask_stats", device=args.device)
        sm_tr = sam_m_ext.extract(train_imgs)
        sm_ev = {
            "clean": (
                sam_m_ext.extract([r.image for r in ood_clean]),
                np.asarray([r.label for r in ood_clean], dtype=np.int64),
                [r.generator for r in ood_clean],
            )
        }
        del sam_m_ext
        all_rows.extend(_eval_models("sam_mask_stats", sm_tr, y_tr, sm_ev, args.epochs, args.device, args.seed))

        qh_ext = QwenVLFeatureExtractor(
            model_id="Qwen/Qwen2.5-VL-3B-Instruct", mode="hidden", device=args.device
        )
        qh_tr = qh_ext.extract(train_imgs)
        qh_ev = {
            "clean": (
                qh_ext.extract([r.image for r in ood_clean]),
                np.asarray([r.label for r in ood_clean], dtype=np.int64),
                [r.generator for r in ood_clean],
            )
        }
        del qh_ext
        all_rows.extend(_eval_models("qwen_hidden", qh_tr, y_tr, qh_ev, args.epochs, args.device, args.seed))

    print("\n| Feature Set | Classifier | Condition | OOD AUC | OOD Acc | OOD F1 |")
    print("|---|---|---|---:|---:|---:|")
    for r in all_rows:
        print(
            f"| {r['feature_set']} | {r['classifier']} | {r['condition']} | "
            f"{float(r['ood_auc']):.4f} | {float(r['ood_acc']):.4f} | {float(r['ood_f1']):.4f} |"
        )

    args.out_json.write_text(json.dumps(all_rows, indent=2))
    print(f"\nSaved to {args.out_json}")


if __name__ == "__main__":
    main()

