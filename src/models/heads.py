from typing import Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None


if nn is not None:

    class MLPHead(nn.Module):

        def __init__(
            self,
            in_dim: int,
            hidden_dim: int = 512,
            emb_dim: int = 128,
            dropout: float = 0.3,
        ) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, emb_dim),
            )
            self.classifier = nn.Linear(emb_dim, 1)

        def forward(self, x: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
            raw_emb = self.encoder(x)
            norm_emb = F.normalize(raw_emb, p=2, dim=1)
            logits = self.classifier(raw_emb).squeeze(-1)
            return logits, norm_emb

else:

    class MLPHead:
        def __init__(self, *args, **kwargs) -> None:
            raise ImportError("PyTorch is required to instantiate MLPHead.")


def compute_centroid_scores(
    train_embs: np.ndarray,
    train_labels: np.ndarray,
    eval_embs: np.ndarray,
) -> np.ndarray:
    eps = 1e-8
    train_norm = train_embs / (np.linalg.norm(train_embs, axis=1, keepdims=True) + eps)
    eval_norm = eval_embs / (np.linalg.norm(eval_embs, axis=1, keepdims=True) + eps)

    real_mask = train_labels == 0
    ai_mask = train_labels == 1
    if not np.any(real_mask) or not np.any(ai_mask):
        raise ValueError("Both real (0) and AI (1) samples are required to compute centroids.")

    c_real = train_norm[real_mask].mean(axis=0)
    c_ai = train_norm[ai_mask].mean(axis=0)
    c_real = c_real / (np.linalg.norm(c_real) + eps)
    c_ai = c_ai / (np.linalg.norm(c_ai) + eps)

    sim_real = eval_norm @ c_real
    sim_ai = eval_norm @ c_ai
    return sim_ai - sim_real

