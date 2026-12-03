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


def load_manual_dir(image_root: Path) -> list[SampleRecord]:
    records: list[SampleRecord] = []
    for sub in sorted(p for p in image_root.iterdir() if p.is_dir()):
        name = sub.name.lower()
        label = LABEL_REAL if name in {"real", "nature", "human"} else LABEL_AI
        records.extend(
            iter_image_folder(sub, label=label, generator=name, source="manual_test")
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual test image evaluation")
    parser.add_argument("--image-dir", type=Path, default=Path("image"))
    parser.add_argument("--qwen-model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--train-rows", type=int, default=250)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-json", type=Path, default=Path("manual_eval_results.json"))
    args = parser.parse_args()

    coco_records = list(
        iter_coco_ai_paired(split="train", streaming=True, max_rows=args.train_rows)
    )
    splits = build_logo_splits(coco_records, holdout_generators=["sd35", "midjourney_v6", "dalle3"])
    train_recs = balance_records(splits["train"], balance_real_fake=True, seed=args.seed)
    manual_recs = load_manual_dir(args.image_dir)

    print("Train:", summarize_records(train_recs))
    print("Manual test:", summarize_records(manual_recs))

    y_tr = np.asarray([r.label for r in train_recs], dtype=np.int64)
    y_man = np.asarray([r.label for r in manual_recs], dtype=np.int64)
    gens_man = [r.generator for r in manual_recs]
    tr_imgs = [r.image for r in train_recs]
    man_imgs = [r.image for r in manual_recs]

    sam_ext = SAMFeatureExtractor(model_id="facebook/sam-vit-base", mode="encoder", device=args.device)
    sam_tr = sam_ext.extract(tr_imgs, batch_size=2)
    sam_man = sam_ext.extract(man_imgs, batch_size=2)
    del sam_ext
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    qwen_ext = QwenVLFeatureExtractor(
        model_id=args.qwen_model, mode="vision", device=args.device
    )
    qwen_tr = qwen_ext.extract(tr_imgs)
    qwen_man = qwen_ext.extract(man_imgs)
    del qwen_ext
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    fusion_tr = _l2_norm(np.concatenate([_l2_norm(sam_tr), _l2_norm(qwen_tr)], axis=1))
    fusion_man = _l2_norm(np.concatenate([_l2_norm(sam_man), _l2_norm(qwen_man)], axis=1))

    feature_sets = {
        "sam_encoder": (sam_tr, sam_man),
        "qwen_vision": (qwen_tr, qwen_man),
        "fusion_sam_qwen": (fusion_tr, fusion_man),
    }

    summary_rows: list[dict[str, object]] = []
    per_image_scores: dict[str, np.ndarray] = {}

    for fset_name, (X_tr, X_ev) in feature_sets.items():
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_ev_s = scaler.transform(X_ev)

        lr = LogisticRegression(max_iter=1000, C=1.0, random_state=args.seed).fit(X_tr_s, y_tr)
        svm = SVC(kernel="rbf", C=1.0, probability=True, random_state=args.seed).fit(X_tr_s, y_tr)
        mlp, _ = train_mlp_head(
            X_tr, y_tr, loss_mode="bce", epochs=args.epochs, batch_size=32, lr=1e-3, device=args.device, seed=args.seed
        )

        for clf_name, scores in [
            ("LinearProbe", lr.predict_proba(X_ev_s)[:, 1]),
            ("SVM (RBF)", svm.predict_proba(X_ev_s)[:, 1]),
            ("MLPHead (bce)", predict_mlp_scores(mlp, X_ev, X_tr, y_tr, False, args.device)),
        ]:
            m = evaluate_binary_predictions(y_man, scores, threshold=0.5, generators=gens_man)
            real_mask = y_man == 0
            real_acc = float(np.mean((scores[real_mask] < 0.5))) if np.any(real_mask) else float("nan")
            summary_rows.append(
                {
                    "feature_set": fset_name,
                    "classifier": clf_name,
                    "roc_auc": m["roc_auc"],
                    "accuracy": m["accuracy"],
                    "f1": m["f1"],
                    "real_acc": round(real_acc, 4),
                    "per_generator": m.get("per_generator", {}),
                }
            )
            per_image_scores[f"{fset_name}|{clf_name}"] = scores

    print("\n| Feature Set | Classifier | ROC-AUC | Acc | F1 | Real Acc | Gemeni Rec | GPT Rec |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in summary_rows:
        pg = r["per_generator"]
        gem_rec = pg.get("gemeni", {}).get("ai_recall", float("nan"))
        gpt_rec = pg.get("gpt", {}).get("ai_recall", float("nan"))
        print(
            f"| {r['feature_set']} | {r['classifier']} | {r['roc_auc']:.4f} | "
            f"{r['accuracy']:.4f} | {r['f1']:.4f} | {r['real_acc']:.4f} | "
            f"{gem_rec:.4f} | {gpt_rec:.4f} |"
        )

    key_sam = "sam_encoder|SVM (RBF)"
    key_qwen = "qwen_vision|LinearProbe"
    key_fus = "fusion_sam_qwen|LinearProbe"
    print("\n=== Per-Image Predictions ===")
    print("| File | True | SAM (SVM) | Qwen (LR) | Fusion (LR) |")
    print("|---|---|---:|---:|---:|")
    per_image_list = []
    for idx, rec in enumerate(manual_recs):
        fname = rec.group_id.split("_", 3)[-1]
        p_sam = float(per_image_scores[key_sam][idx])
        p_qwen = float(per_image_scores[key_qwen][idx])
        p_fus = float(per_image_scores[key_fus][idx])
        true_str = f"{rec.generator} ({'AI' if rec.label == 1 else 'Real'})"
        print(f"| {fname} | {true_str} | {p_sam:.3f} | {p_qwen:.3f} | {p_fus:.3f} |")
        per_image_list.append(
            {
                "file": fname,
                "label": int(rec.label),
                "generator": rec.generator,
                "sam_svm": round(p_sam, 4),
                "qwen_lr": round(p_qwen, 4),
                "fusion_lr": round(p_fus, 4),
            }
        )

    args.out_json.write_text(
        json.dumps({"summary": summary_rows, "per_image": per_image_list}, indent=2)
    )
    print(f"\nSaved to {args.out_json}")


if __name__ == "__main__":
    main()

