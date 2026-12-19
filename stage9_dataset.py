"""STIPLAR single-line adapter for the official TextFlux LoRA trainer.

The upstream trainer imports ``DynamicConcatDataset`` without passing a data
path.  Stage 9 places this module behind that import and supplies a locked CSV
manifest through environment variables.  Each item has the same three-part
contract as the official TextFlux dataset:

    normalized target image, prompt, binary inpainting mask

The target crop is pasted into the annotated source polygon to form supervised
training ground truth.  It is not used by Stage 9 validation/test inference.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features


PROMPT = (
    "The pair of images highlights some white words on a black background, "
    "as well as their style on a real-world scene image. [IMAGE1] is a "
    "template image rendering the text, with the words {words}; [IMAGE2] "
    "shows the text content {words} naturally and correspondingly integrated "
    "into the image."
)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError(f"Stage 9 training manifest is empty: {path}")
    required = {
        "pair_id", "source_crop", "target_crop", "full_scene",
        "target_text", "source_sha256", "target_sha256",
    }
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"Training manifest lacks columns: {sorted(missing)}")
    return rows


def _repo_path(repo: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repo / path


def _annotations(path: Path) -> dict[str, dict]:
    mapping: dict[str, dict] = {}
    for number, line in enumerate(
        path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1
    ):
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) < 11:
            raise ValueError(f"Malformed annotation {path}:{number}: {line!r}")
        crop_name, full_name = parts[0], parts[-9]
        values = [float(value) for value in parts[-8:]]
        polygon = [values[index:index + 2] for index in range(0, 8, 2)]
        record = {
            "crop_name": crop_name,
            "full_name": full_name,
            "source_text": " ".join(parts[1:-9]),
            "polygon": polygon,
        }
        mapping[crop_name] = record
        mapping.setdefault(Path(crop_name).stem, record)
    return mapping


_ANNOTATION_CACHE: dict[Path, dict[str, dict]] = {}


def _source_geometry(repo: Path, row: dict[str, str]) -> dict:
    source_crop = _repo_path(repo, row["source_crop"])
    group = source_crop.parent.parent
    annotation_file = group / "i_s_full.txt"
    if annotation_file not in _ANNOTATION_CACHE:
        if not annotation_file.is_file():
            raise FileNotFoundError(f"Missing source geometry: {annotation_file}")
        _ANNOTATION_CACHE[annotation_file] = _annotations(annotation_file)
    annotation = (
        _ANNOTATION_CACHE[annotation_file].get(source_crop.name)
        or _ANNOTATION_CACHE[annotation_file].get(source_crop.stem)
    )
    if annotation is None:
        raise KeyError(f"No i_s_full.txt entry for {source_crop.name}")

    full_scene = _repo_path(repo, row["full_scene"])
    if not full_scene.is_file():
        fallback = group / "i_full" / annotation["full_name"]
        if not fallback.is_file():
            raise FileNotFoundError(f"Missing full scene: {full_scene}")
        full_scene = fallback
    with Image.open(full_scene) as image:
        scene_size = image.size
    if full_scene.stem != Path(annotation["full_name"]).stem:
        raise RuntimeError(
            f"Full-scene mismatch for {row['pair_id']}: "
            f"{full_scene.name} != {annotation['full_name']}"
        )

    points = annotation["polygon"]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        raise ValueError(f"Empty source polygon for {row['pair_id']}")
    if left < 0 or top < 0 or right > scene_size[0] or bottom > scene_size[1]:
        raise ValueError(f"Source polygon outside scene for {row['pair_id']}")

    # These values exactly match Stage 8 context protocol v3.
    pad_x = max(4, round(width * 0.10))
    pad_y = max(4, round(height * 0.10))
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    scale_x, scale_y = (width + 2 * pad_x) / width, (height + 2 * pad_y) / height
    padded = [
        [
            max(0, min(scene_size[0], round(center_x + (x - center_x) * scale_x))),
            max(0, min(scene_size[1], round(center_y + (y - center_y) * scale_y))),
        ]
        for x, y in points
    ]
    px, py = [p[0] for p in padded], [p[1] for p in padded]
    padded_box = [int(min(px)), int(min(py)), int(max(px)), int(max(py))]

    context_w = min(scene_size[0], max(256, math.ceil((padded_box[2] - padded_box[0]) * 3.0)))
    context_h = min(scene_size[1], max(256, math.ceil((padded_box[3] - padded_box[1]) * 6.0)))
    context_x = max(0, min(scene_size[0] - context_w,
                           math.floor((padded_box[0] + padded_box[2] - context_w) / 2)))
    context_y = max(0, min(scene_size[1] - context_h,
                           math.floor((padded_box[1] + padded_box[3] - context_h) / 2)))
    resize_scale = 1024 / max(context_w, context_h)
    resized_w = max(1, min(1024, round(context_w * resize_scale)))
    resized_h = max(1, min(1024, round(context_h * resize_scale)))
    letter_x, letter_y = (1024 - resized_w) // 2, (1024 - resized_h) // 2
    sx, sy = resized_w / context_w, resized_h / context_h
    input_polygon = [
        [(x - context_x) * sx + letter_x, (y - context_y) * sy + letter_y]
        for x, y in padded
    ]
    return {
        "full_scene": full_scene,
        "scene_size": scene_size,
        "source_polygon": points,
        "padded_polygon": padded,
        "context_bbox": [context_x, context_y, context_x + context_w, context_y + context_h],
        "context_size": [context_w, context_h],
        "resized_size": [resized_w, resized_h],
        "letterbox_xy": [letter_x, letter_y],
        "input_polygon": input_polygon,
    }


def _edge_letterbox(image: Image.Image, geometry: dict) -> Image.Image:
    width, height = geometry["resized_size"]
    x, y = geometry["letterbox_xy"]
    resized = image.resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (1024, 1024))
    canvas.paste(resized, (x, y))
    if x:
        canvas.paste(resized.crop((0, 0, 1, height)).resize((x, height)), (0, y))
    if 1024 > x + width:
        canvas.paste(
            resized.crop((width - 1, 0, width, height)).resize((1024 - x - width, height)),
            (x + width, y),
        )
    if y:
        canvas.paste(canvas.crop((0, y, 1024, y + 1)).resize((1024, y)), (0, 0))
    if 1024 > y + height:
        canvas.paste(
            canvas.crop((0, y + height - 1, 1024, y + height)).resize((1024, 1024 - y - height)),
            (0, y + height),
        )
    return canvas


def _target_context(repo: Path, row: dict[str, str], geometry: dict) -> Image.Image:
    """Composite target reference into the source polygon inside its context."""
    with Image.open(geometry["full_scene"]) as image:
        context = image.convert("RGB").crop(tuple(geometry["context_bbox"]))
    with Image.open(_repo_path(repo, row["target_crop"])) as image:
        target = image.convert("RGB")

    context_np = np.asarray(context).copy()
    target_w, target_h = target.size
    context_x, context_y = geometry["context_bbox"][:2]
    destination = np.asarray(
        [[x - context_x, y - context_y] for x, y in geometry["source_polygon"]],
        dtype=np.float32,
    )
    source = np.asarray(
        [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
        dtype=np.float64,
    )
    destination = destination.astype(np.float64)

    # PIL expects the inverse perspective transform: each output coordinate
    # maps to a coordinate in the target crop. Solve its eight coefficients
    # directly so Stage 9 has no extra OpenCV dependency.
    equations, results = [], []
    for (x, y), (u, v) in zip(destination, source):
        equations.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        results.append(u)
        equations.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        results.append(v)
    coefficients = np.linalg.solve(
        np.asarray(equations, dtype=np.float64), np.asarray(results, dtype=np.float64)
    ).tolist()
    out_w, out_h = geometry["context_size"]
    warped = np.asarray(target.transform(
        (out_w, out_h), Image.Transform.PERSPECTIVE, coefficients,
        resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0),
    ))
    alpha_image = Image.new("L", target.size, 255).transform(
        (out_w, out_h), Image.Transform.PERSPECTIVE, coefficients,
        resample=Image.Resampling.NEAREST, fillcolor=0,
    )
    alpha = np.asarray(alpha_image)
    context_np[alpha > 0] = warped[alpha > 0]
    return Image.fromarray(context_np, mode="RGB")


def _arabic_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    if not path.is_file():
        raise FileNotFoundError(f"Missing Stage 9 Arabic font: {path}")
    if not features.check("raqm"):
        raise RuntimeError(
            "This Pillow build lacks libraqm. Stage 9 refuses to train with "
            "unshaped Arabic glyph templates. Install a Pillow build with RAQM."
        )
    return ImageFont.truetype(str(path), size=size, layout_engine=ImageFont.Layout.RAQM)


def _glyph(text: str, font_path: Path) -> Image.Image:
    image = Image.new("RGB", (1024, 160), "black")
    draw = ImageDraw.Draw(image)
    probe = _arabic_font(font_path, 100)
    box = draw.textbbox((0, 0), text, font=probe, direction="rtl")
    width, height = max(1, box[2] - box[0]), max(1, box[3] - box[1])
    size = max(12, min(140, int(100 * min(920 / width, 120 / height))))
    font = _arabic_font(font_path, size)
    draw.text((512, 80), text, fill="white", font=font, anchor="mm", direction="rtl")
    return image


def _resize_for_training(image: Image.Image, mask: Image.Image, long_side: int) -> tuple[Image.Image, Image.Image]:
    width, height = image.size
    scale = long_side / max(width, height)
    new_w = max(32, int(width * scale) // 32 * 32)
    new_h = max(32, int(height * scale) // 32 * 32)
    return (
        image.resize((new_w, new_h), Image.Resampling.LANCZOS),
        mask.resize((new_w, new_h), Image.Resampling.NEAREST),
    )


def build_training_sample(
    row: dict[str, str], repo: Path, font_path: Path, resolution: int
) -> tuple[Image.Image, Image.Image, dict]:
    geometry = _source_geometry(repo, row)
    target_context = _target_context(repo, row, geometry)
    target_canvas = _edge_letterbox(target_context, geometry)
    scene_mask = Image.new("L", (1024, 1024), 0)
    points = [(round(x), round(y)) for x, y in geometry["input_polygon"]]
    ImageDraw.Draw(scene_mask).polygon(points, fill=255)
    if scene_mask.getbbox() is None:
        raise RuntimeError(f"Training mask is empty for {row['pair_id']}")

    glyph = _glyph(row["target_text"].strip(), font_path)
    combined = Image.new("RGB", (1024, 1184), "black")
    combined.paste(glyph, (0, 0))
    combined.paste(target_canvas, (0, 160))
    combined_mask = Image.new("L", combined.size, 0)
    combined_mask.paste(scene_mask, (0, 160))
    combined, combined_mask = _resize_for_training(combined, combined_mask, resolution)
    metadata = {
        "pair_id": row["pair_id"],
        "target_text": row["target_text"],
        "resolution_long_side": resolution,
        "tensor_size": list(combined.size),
        "mask_bbox": list(combined_mask.getbbox() or ()),
        "context_protocol": "source_context_letterbox_1024_v3",
        "target_crop_role": "supervised_training_ground_truth_only",
    }
    return combined, combined_mask, metadata


def generate_prompt(text: str) -> str:
    quoted = f"'{text}'"
    return PROMPT.format(words=quoted)


class DynamicConcatDataset:
    """Drop-in dataset used by the upstream single-line TextFlux trainer."""

    def __init__(self, *args, **kwargs):
        del args, kwargs
        manifest_value = os.environ.get("STAGE9_DATASET_MANIFEST", "")
        repo_value = os.environ.get("STAGE9_REPO_ROOT", "")
        font_value = os.environ.get("STAGE9_FONT_PATH", "")
        if not manifest_value or not repo_value or not font_value:
            raise RuntimeError(
                "STAGE9_DATASET_MANIFEST, STAGE9_REPO_ROOT and STAGE9_FONT_PATH "
                "must be set by stage9_textflux.py."
            )
        self.repo = Path(repo_value).resolve()
        self.manifest = Path(manifest_value).resolve()
        self.font_path = Path(font_value).resolve()
        self.rows = _read_rows(self.manifest)
        values = os.environ.get("STAGE9_RESOLUTIONS", "512").split(",")
        self.resolutions = [int(value) for value in values if value.strip()]
        if not self.resolutions or any(value < 256 or value % 32 for value in self.resolutions):
            raise ValueError("Stage 9 resolutions must be multiples of 32 and at least 256.")
        print(
            f"Stage9 STIPLAR dataset: {len(self.rows)} locked training pairs; "
            f"resolutions={self.resolutions}",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import torch

        row = self.rows[index]
        resolution = random.choice(self.resolutions)
        image, mask, _metadata = build_training_sample(
            row, self.repo, self.font_path, resolution
        )
        image_np = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        mask_np = np.asarray(mask, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).contiguous()
        mask_tensor = torch.from_numpy(mask_np).contiguous()
        return image_tensor, generate_prompt(row["target_text"].strip()), mask_tensor


if __name__ == "__main__":
    manifest = Path(os.environ["STAGE9_DATASET_MANIFEST"])
    dataset = DynamicConcatDataset()
    image, prompt, mask = dataset[0]
    print(json.dumps({
        "manifest": str(manifest), "items": len(dataset),
        "image_shape": list(image.shape), "mask_shape": list(mask.shape),
        "prompt": prompt, "mask_pixels": int((mask > 0).sum()),
    }, ensure_ascii=False, indent=2))