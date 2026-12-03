import io
from dataclasses import replace
from typing import Iterable

from PIL import Image, ImageFilter

from src.data.schema import SampleRecord


def apply_jpeg_compression(img: Image.Image, quality: int) -> Image.Image:
    q = max(1, min(95, int(quality)))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=q)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def apply_gaussian_blur(img: Image.Image, radius: float) -> Image.Image:
    return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=float(radius)))


def apply_downscale_upscale(img: Image.Image, scale: float) -> Image.Image:
    s = max(0.1, min(1.0, float(scale)))
    w, h = img.size
    nw, nh = max(8, int(round(w * s))), max(8, int(round(h * s)))
    down = img.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR)
    return down.resize((w, h), Image.Resampling.BICUBIC)


def degrade_records(
    records: Iterable[SampleRecord],
    mode: str,
    param: float,
) -> list[SampleRecord]:
    out: list[SampleRecord] = []
    for rec in records:
        if mode == "jpeg":
            new_img = apply_jpeg_compression(rec.image, quality=int(param))
        elif mode == "blur":
            new_img = apply_gaussian_blur(rec.image, radius=float(param))
        elif mode == "resize":
            new_img = apply_downscale_upscale(rec.image, scale=float(param))
        else:
            raise ValueError(f"Unsupported degradation mode: {mode!r}")
        out.append(replace(rec, image=new_img))
    return out

