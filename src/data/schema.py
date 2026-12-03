from dataclasses import dataclass
from typing import Optional

from PIL import Image

LABEL_REAL: int = 0
LABEL_AI: int = 1

_GENERATOR_ALIASES: dict[str, str] = {
    "real": "real",
    "human": "real",
    "coco": "real_coco",
    "coco_image": "real_coco",
    "imagenet": "real_imagenet",
    "sd21": "sd21",
    "sd_21": "sd21",
    "sd2.1": "sd21",
    "stable_diffusion_2.1": "sd21",
    "stable diffusion 2.1": "sd21",
    "sdxl": "sdxl",
    "sd_xl": "sdxl",
    "stable_diffusion_xl": "sdxl",
    "sd3": "sd3",
    "sd_3": "sd3",
    "stable_diffusion_3": "sd3",
    "stable diffusion 3": "sd3",
    "sd35": "sd35",
    "sd_35": "sd35",
    "sd3.5": "sd35",
    "stable_diffusion_3.5": "sd35",
    "stable diffusion 3.5": "sd35",
    "dalle": "dalle3",
    "dalle3": "dalle3",
    "dalle_3": "dalle3",
    "dall-e 3": "dalle3",
    "dall-e-3": "dalle3",
    "midjourney": "midjourney_v6",
    "midjourney_v6": "midjourney_v6",
    "midjourney v6": "midjourney_v6",
    "mjv6": "midjourney_v6",
}


def normalize_generator_name(raw_name: Optional[str], is_real: bool = False) -> str:
    if is_real:
        if raw_name:
            key = raw_name.strip().lower().replace("-", "_")
            if key in _GENERATOR_ALIASES and _GENERATOR_ALIASES[key].startswith("real"):
                return _GENERATOR_ALIASES[key]
        return "real"

    if not raw_name:
        return "unknown_ai"

    key = raw_name.strip().lower()
    if key in _GENERATOR_ALIASES:
        return _GENERATOR_ALIASES[key]

    normalized = key.replace(" ", "_").replace("-", "_")
    return _GENERATOR_ALIASES.get(normalized, normalized)


@dataclass
class SampleRecord:

    image: Image.Image
    label: int
    generator: str
    source: str
    group_id: str
    caption: Optional[str] = None

