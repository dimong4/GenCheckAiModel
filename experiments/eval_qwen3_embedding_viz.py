import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from experiments.eval_manual_images import load_manual_dir
from experiments.run_logo_ablation import predict_mlp_scores, train_mlp_head
from src.data import balance_records, build_logo_splits, iter_coco_ai_paired, summarize_records
from src.eval import evaluate_binary_predictions
from src.models import Qwen3VLEmbeddingExtractor


def _reduce_2d(X: np.ndarray, seed: int) -> tuple[np.ndarray, str]:
    try:
        import umap

        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=seed)
        return reducer.fit_transform(X), "UMAP"
    except ImportError:
        perplexity = min(30, max(5, len(X) // 10))
        reducer = TSNE(n_components=2, perplexity=perplexity, metric="cosine", random_state=seed)
        return reducer.fit_transform(X), "t-SNE"


def plot_2d_embeddings(
    coords: np.ndarray,
    labels: np.ndarray,
    generators: list[str],
    method_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=150)

    real_mask = labels == 0
    ai_mask = labels == 1
    axes[0].scatter(coords[real_mask, 0], coords[real_mask, 1], c="#1f77b4", label="Real", alpha=0.75, s=30)
    axes[0].scatter(coords[ai_mask, 0], coords[ai_mask, 1], c="#d62728", label="AI", alpha=0.75, s=30, marker="x")
    axes[0].set_title(f"Qwen3-VL-Embedding-2B ({method_name}): Real vs AI")
    axes[0].legend()
    axes[0].grid(True, alpha=0.2)

    unique_gens = sorted(set(generators))
    cmap = plt.cm.get_cmap("tab10", max(10, len(unique_gens)))
    for i, gen in enumerate(unique_gens):
        idx = [j for j, g in enumerate(generators) if g == gen]
        is_real = gen.startswith("real")
        axes[1].scatter(
            coords[idx, 0],
            coords[idx, 1],
            color=cmap(i),
            label=f"{gen} ({len(idx)})",
            marker="o" if is_real else "^",
            alpha=0.8,
            s=36,
        )
    axes[1].set_title(f"Qwen3-VL-Embedding-2B ({method_name}): By Generator")
    axes[1].legend(fontsize=8, loc="best")
    axes[1].grid(True, alpha=0.2)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-VL-Embedding 2D Viz & OOD Eval")
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-Embedding-2B")
    parser.add_argument("--image-dir", type=Path, default=Path("image"))
    parser.add_argument("--train-rows", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-plot", type=Path, default=Path("qwen3_vl_2d.png"))
    parser.add_argument("--out-json", type=Path, default=Path("qwen3_vl_eval.json"))
    args = parser.parse_args()

    coco_records = list(
        iter_coco_ai_paired(split="train", streaming=True, max_rows=args.train_rows)
    )
    splits = build_logo_splits(coco_records, holdout_generators=["sd35", "midjourney_v6", "dalle3"])
    train_recs = balance_records(splits["train"], balance_real_fake=True, seed=args.seed)
    ood_recs = splits["ood_test"]
    manual_recs = load_manual_dir(args.image_dir)

    print("Train:", summarize_records(train_recs))
    print("COCOAI OOD:", summarize_records(ood_recs))
    print("Manual:", summarize_records(manual_recs))

    ext = Qwen3VLEmbeddingExtractor(model_id=args.model_id, device=args.device)
    X_tr = ext.extract([r.image for r in train_recs], batch_size=args.batch_size)
    X_ood = ext.extract([r.image for r in ood_recs], batch_size=args.batch_size)
    X_man = ext.extract([r.image for r in manual_recs], batch_size=args.batch_size)

    y_tr = np.asarray([r.label for r in train_recs], dtype=np.int64)
    y_ood = np.asarray([r.label for r in ood_recs], dtype=np.int64)
    y_man = np.asarray([r.label for r in manual_recs], dtype=np.int64)

    X_all = np.concatenate([X_tr, X_ood, X_man], axis=0)
    y_all = np.concatenate([y_tr, y_ood, y_man], axis=0)
    gens_all = (
        [r.generator for r in train_recs]
        + [r.generator for r in ood_recs]
        + [f"manual_{r.generator}" for r in manual_recs]
    )
    sil_all = float(silhouette_score(X_all, y_all, metric="cosine"))
    sil_tr = float(silhouette_score(X_tr, y_tr, metric="cosine"))
    coords, method_name = _reduce_2d(X_all, seed=args.seed)
    plot_2d_embeddings(coords, y_all, gens_all, method_name, args.out_plot)
    print(f"2D Plot ({method_name}) saved to {args.out_plot} | Silhouette train={sil_tr:.4f}, all={sil_all:.4f}")

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_ood_s = scaler.transform(X_ood)
    X_man_s = scaler.transform(X_man)

    lr = LogisticRegression(max_iter=1000, C=1.0, random_state=args.seed).fit(X_tr_s, y_tr)
    svm = SVC(kernel="rbf", C=1.0, probability=True, random_state=args.seed).fit(X_tr_s, y_tr)
    mlp, _ = train_mlp_head(
        X_tr, y_tr, loss_mode="bce", epochs=args.epochs, batch_size=32, lr=1e-3, device=args.device, seed=args.seed
    )

    eval_table = []
    man_scores = {}
    for eval_name, X_ev, X_ev_s, y_ev, gens_ev in [
        ("cocoai_ood", X_ood, X_ood_s, y_ood, [r.generator for r in ood_recs]),
        ("manual_image", X_man, X_man_s, y_man, [r.generator for r in manual_recs]),
    ]:
        for clf_name, scores in [
            ("LinearProbe", lr.predict_proba(X_ev_s)[:, 1]),
            ("SVM (RBF)", svm.predict_proba(X_ev_s)[:, 1]),
            ("MLPHead (bce)", predict_mlp_scores(mlp, X_ev, X_tr, y_tr, False, args.device)),
        ]:
            m = evaluate_binary_predictions(y_ev, scores, threshold=0.5, generators=gens_ev)
            real_mask = y_ev == 0
            real_acc = float(np.mean(scores[real_mask] < 0.5)) if np.any(real_mask) else float("nan")
            eval_table.append(
                {
                    "eval_set": eval_name,
                    "classifier": clf_name,
                    "roc_auc": m["roc_auc"],
                    "accuracy": m["accuracy"],
                    "f1": m["f1"],
                    "real_acc": round(real_acc, 4),
                    "per_generator": m.get("per_generator", {}),
                }
            )
            if eval_name == "manual_image":
                man_scores[clf_name] = scores

    print("\n| Eval Set | Classifier | ROC-AUC | Acc | F1 | Real Acc |")
    print("|---|---|---:|---:|---:|---:|")
    for r in eval_table:
        print(
            f"| {r['eval_set']} | {r['classifier']} | {r['roc_auc']:.4f} | "
            f"{r['accuracy']:.4f} | {r['f1']:.4f} | {r['real_acc']:.4f} |"
        )

    print("\n=== Manual Image Predictions (Qwen3-VL-Embedding-2B) ===")
    print("| File | True | LinearProbe | SVM (RBF) | MLPHead |")
    print("|---|---|---:|---:|---:|")
    per_image = []
    for idx, rec in enumerate(manual_recs):
        fname = rec.group_id.split("_", 3)[-1]
        p_lr = float(man_scores["LinearProbe"][idx])
        p_svm = float(man_scores["SVM (RBF)"][idx])
        p_mlp = float(man_scores["MLPHead (bce)"][idx])
        print(f"| {fname} | {rec.generator} ({'AI' if rec.label == 1 else 'Real'}) | {p_lr:.3f} | {p_svm:.3f} | {p_mlp:.3f} |")
        per_image.append(
            {"file": fname, "label": int(rec.label), "generator": rec.generator, "lr": round(p_lr, 4), "svm": round(p_svm, 4), "mlp": round(p_mlp, 4)}
        )

    args.out_json.write_text(
        json.dumps(
            {
                "method_2d": method_name,
                "silhouette_train": round(sil_tr, 4),
                "silhouette_all": round(sil_all, 4),
                "summary": eval_table,
                "per_image": per_image,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

