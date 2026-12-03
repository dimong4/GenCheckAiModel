from typing import Iterable, Optional, Sequence

import numpy as np
from PIL import Image

try:
    import torch
except ImportError:
    torch = None


def pool_spatial_features(feat_map: np.ndarray) -> np.ndarray:
    if feat_map.ndim != 3:
        raise ValueError(f"Expected 3D [C, H, W] feature map, got shape {feat_map.shape}")

    c, h, w = feat_map.shape
    mean_vec = feat_map.mean(axis=(1, 2))
    max_vec = feat_map.max(axis=(1, 2))

    if h > 1 and w > 1:
        dy = np.abs(feat_map[:, 1:, :] - feat_map[:, :-1, :]).mean(axis=(1, 2))
        dx = np.abs(feat_map[:, :, 1:] - feat_map[:, :, :-1]).mean(axis=(1, 2))
        inconsistency = 0.5 * (dx + dy)
    else:
        inconsistency = np.zeros(c, dtype=feat_map.dtype)

    vec = np.concatenate([mean_vec, max_vec, inconsistency], axis=0).astype(np.float32)
    norm = np.linalg.norm(vec) + 1e-8
    return vec / norm


def _mask_perimeter(mask: np.ndarray) -> float:
    m = mask.astype(np.int32)
    padded = np.pad(m, 1, mode="constant", constant_values=0)
    vert = np.abs(padded[1:, :] - padded[:-1, :]).sum()
    horiz = np.abs(padded[:, 1:] - padded[:, :-1]).sum()
    return float(vert + horiz)


def compute_sam_mask_statistics(
    masks: Sequence[dict],
    image_hw: tuple[int, int],
) -> np.ndarray:
    h, w = image_hw
    total_area = max(1, h * w)
    if not masks:
        return np.array(
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )

    covered = np.zeros((h, w), dtype=bool)
    stabilities, ious, areas, isos = [], [], [], []

    for m in masks:
        seg = np.asarray(m["segmentation"], dtype=bool)
        if seg.shape != (h, w):
            continue
        covered |= seg
        area = float(m.get("area", seg.sum()))
        if area <= 0:
            continue
        areas.append(area)
        stabilities.append(float(m.get("stability_score", 0.0)))
        ious.append(float(m.get("predicted_iou", 0.0)))
        perim = _mask_perimeter(seg)
        isos.append((perim ** 2) / (4.0 * np.pi * area + 1e-6))

    if not areas:
        return np.array(
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )

    areas_arr = np.asarray(areas, dtype=np.float64)
    probs = areas_arr / (areas_arr.sum() + 1e-8)
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
    if len(areas_arr) > 1:
        entropy /= np.log(len(areas_arr))

    stab_arr = np.asarray(stabilities, dtype=np.float64)
    iou_arr = np.asarray(ious, dtype=np.float64)
    iso_arr = np.asarray(isos, dtype=np.float64)

    return np.array(
        [
            len(areas) / (total_area / 1e6 + 1e-6),
            1.0 - float(covered.mean()),
            float(stab_arr.mean()),
            float(stab_arr.std()),
            float(np.quantile(stab_arr, 0.10)),
            float(iou_arr.mean()),
            float(iou_arr.std()),
            float(np.quantile(iou_arr, 0.10)),
            entropy,
            float(iso_arr.mean()),
            float(iso_arr.std()),
            float(np.quantile(iso_arr, 0.90)),
        ],
        dtype=np.float32,
    )


class QwenVLFeatureExtractor:

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        mode: str = "vision",
        device: str = "cuda",
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 512 * 28 * 28,
        prompt: str = "Analyze this image for visual artifacts or synthetic generation.",
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for QwenVLFeatureExtractor.")
        if mode not in {"vision", "hidden"}:
            raise ValueError(f"Unsupported mode {mode!r}; expected 'vision' or 'hidden'.")

        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.mode = mode
        self.device = device
        self.prompt = prompt
        self.processor = AutoProcessor.from_pretrained(
            model_id, min_pixels=min_pixels, max_pixels=max_pixels
        )
        if hasattr(self.processor, "image_processor") and hasattr(
            self.processor.image_processor, "size"
        ):
            ip_size = self.processor.image_processor.size
            if isinstance(ip_size, dict) and "longest_edge" in ip_size:
                ip_size["shortest_edge"] = min_pixels
                ip_size["longest_edge"] = max_pixels

        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=dtype, attn_implementation="sdpa", low_cpu_mem_usage=True
        ).to(device)
        self.model.eval()

    def extract(self, images: Sequence[Image.Image]) -> np.ndarray:
        from tqdm import tqdm

        feats: list[np.ndarray] = []
        with torch.no_grad():
            for img in tqdm(images, desc=f"QwenVL ({self.mode})"):
                if self.mode == "vision":
                    img_inputs = self.processor.image_processor(images=img, return_tensors="pt")
                    pixel_values = img_inputs["pixel_values"].to(
                        self.model.device, dtype=self.model.dtype
                    )
                    grid_thw = img_inputs["image_grid_thw"].to(self.model.device)
                    vis_tower = getattr(self.model, "visual", None) or getattr(
                        getattr(self.model, "model", None), "visual", None
                    )
                    if vis_tower is None:
                        raise AttributeError(
                            f"Could not locate 'visual' submodule on {type(self.model).__name__}"
                        )
                    vis_out = vis_tower(pixel_values, grid_thw=grid_thw)
                    if not isinstance(vis_out, torch.Tensor):
                        vis_out = vis_out[0]
                    vis_f = vis_out.float()
                    pooled = torch.cat([vis_f.mean(dim=0), vis_f.max(dim=0).values], dim=0)
                    pooled = pooled / (pooled.norm() + 1e-8)
                    feats.append(pooled.cpu().numpy())
                else:
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": img},
                                {"type": "text", "text": self.prompt},
                            ],
                        }
                    ]
                    text = self.processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    inputs = self.processor(
                        text=[text], images=[img], padding=True, return_tensors="pt"
                    ).to(self.model.device)
                    outputs = self.model(**inputs, output_hidden_states=True)
                    last_h = outputs.hidden_states[-1][0, -1, :].float()
                    last_h = last_h / (last_h.norm() + 1e-8)
                    feats.append(last_h.cpu().numpy())

        return np.stack(feats, axis=0).astype(np.float32)


class Qwen3VLEmbeddingExtractor:

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-VL-Embedding-2B",
        device: str = "cuda",
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for Qwen3VLEmbeddingExtractor.")

        from sentence_transformers import SentenceTransformer

        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = SentenceTransformer(
            model_id,
            device=device,
            model_kwargs={"torch_dtype": dtype},
        )

    def extract(self, images: Sequence[Image.Image], batch_size: int = 8) -> np.ndarray:
        embs = self.model.encode(
            list(images),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return np.asarray(embs, dtype=np.float32)


class SAMFeatureExtractor:

    def __init__(
        self,
        model_id: str = "facebook/sam-vit-base",
        mode: str = "encoder",
        device: str = "cuda",
        points_per_batch: int = 64,
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for SAMFeatureExtractor.")
        if mode not in {"encoder", "mask_stats"}:
            raise ValueError(f"Unsupported mode {mode!r}; expected 'encoder' or 'mask_stats'.")

        self.mode = mode
        self.device = device

        if mode == "encoder":
            from transformers import SamModel, SamProcessor

            self.processor = SamProcessor.from_pretrained(model_id)
            dtype = torch.float16 if device.startswith("cuda") else torch.float32
            self.model = SamModel.from_pretrained(model_id, torch_dtype=dtype).to(device)
            self.model.eval()
        else:
            from transformers import pipeline

            dev_arg = 0 if device.startswith("cuda") else -1
            self.mask_pipe = pipeline(
                "mask-generation",
                model=model_id,
                device=dev_arg,
                points_per_batch=points_per_batch,
            )

    def extract(self, images: Sequence[Image.Image], batch_size: int = 2) -> np.ndarray:
        if self.mode == "encoder":
            feats: list[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(images), batch_size):
                    batch = list(images[start : start + batch_size])
                    inputs = self.processor(images=batch, return_tensors="pt")
                    pv = inputs["pixel_values"].to(self.device, dtype=self.model.dtype)
                    vis = self.model.vision_encoder(pv).last_hidden_state
                    vis_np = vis.float().cpu().numpy()
                    for i in range(vis_np.shape[0]):
                        feats.append(pool_spatial_features(vis_np[i]))
            return np.stack(feats, axis=0).astype(np.float32)

        feats = []
        for img in images:
            out = self.mask_pipe(img, points_per_side=16)
            raw_masks = out.get("masks", [])
            scores = out.get("scores", [1.0] * len(raw_masks))
            formatted = [
                {
                    "segmentation": np.asarray(m, dtype=bool),
                    "area": float(np.asarray(m, dtype=bool).sum()),
                    "predicted_iou": float(s),
                    "stability_score": float(s),
                }
                for m, s in zip(raw_masks, scores)
            ]
            feats.append(compute_sam_mask_statistics(formatted, (img.height, img.width)))
        return np.stack(feats, axis=0).astype(np.float32)

