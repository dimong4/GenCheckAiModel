from typing import Optional, Sequence

import numpy as np


def _roc_auc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = y_score[order]

    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos_ranks = float(np.sum(ranks[pos]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def evaluate_binary_predictions(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float = 0.5,
    generators: Optional[Sequence[str]] = None,
) -> dict[str, object]:
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    yp = (ys >= threshold).astype(np.int64)

    metrics: dict[str, object] = {
        "roc_auc": round(_roc_auc_numpy(yt, ys), 4),
        "accuracy": round(float(np.mean(yp == yt)), 4),
        "f1": round(_binary_f1(yt, yp), 4),
        "n_samples": int(len(yt)),
    }

    if generators is not None:
        gens = np.asarray(generators)
        real_mask = yt == 0
        per_gen: dict[str, dict[str, float]] = {}
        for gen in sorted(set(gens.tolist())):
            if str(gen).startswith("real"):
                continue
            ai_mask = (gens == gen) & (yt == 1)
            if not np.any(ai_mask) or not np.any(real_mask):
                continue
            sub_mask = ai_mask | real_mask
            per_gen[str(gen)] = {
                "roc_auc": round(_roc_auc_numpy(yt[sub_mask], ys[sub_mask]), 4),
                "ai_recall": round(float(np.mean(yp[ai_mask] == 1)), 4),
                "n_ai": int(np.sum(ai_mask)),
            }
        metrics["per_generator"] = per_gen

    return metrics


def format_ablation_table(rows: Sequence[dict[str, object]]) -> str:
    lines = [
        "| Experiment | ID AUC | OOD AUC | Gap (ID - OOD) | OOD Acc | OOD F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        id_auc = float(r["id_auc"])
        ood_auc = float(r["ood_auc"])
        gap = id_auc - ood_auc
        lines.append(
            f"| {r['name']} | {id_auc:.4f} | {ood_auc:.4f} | {gap:+.4f} | "
            f"{float(r['ood_acc']):.4f} | {float(r['ood_f1']):.4f} |"
        )
    return "\n".join(lines)

