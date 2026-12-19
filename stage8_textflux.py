"""Stage 8: pretrained TextFlux-LoRA Arabic baseline with bounded context inputs.

This stage consumes the locked Stage 7 STIPLAR Arabic core test manifest.  It
does not train or fine-tune a model.  It generates one deterministic TextFlux
output per locked test pair, records a reproducible runtime lock, and creates
contact sheets plus an automatic Arabic-OCR evaluation.  The generated
review.csv is filled automatically; a human spot check is optional.

Run from the TextFlux repository root:

    python stage8_textflux.py prepare
    sbatch sbatch_my_script8.slurm                  # three-image smoke test
    sbatch --export=ALL,STAGE8_LIMIT=200 sbatch_my_script8.slurm
    python stage8_textflux.py auto-evaluate
    python stage8_textflux.py report

Running without an action prints status.  GPU work is resumable: completed
pair folders are skipped, so increasing STAGE8_LIMIT continues the same run.
"""

from __future__ import annotations

import argparse
import csv
import gc
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
import unicodedata
import venv
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont, features


STAGE7_PREPARED = Path("stage7_arabic_dataset/prepared")
STAGE7_MANIFEST = "test_core_200.csv"
# A new, explicitly versioned input protocol; previous outputs stay intact.
STAGE8_DIR = Path("stage8_arabic_baseline_context")

ENGINE_FILE = Path("run_inference_lora.py")
CHECKPOINT_FILE = Path(
    "weights/textflux-lora-beta/pytorch_lora_weights.safetensors"
)
FONT_FILE = Path("resource/font/Arial-Unicode-Regular.ttf")
CONDA_ENV_NAME = "arabic_textflux"

# These are the settings that passed the Stage 6 official positive control.
SEED = 42
STEPS = 50
GUIDANCE_SCALE = 30.0

# STIPLAR i_s_full.txt gives a source crop, its full-scene filename, and four
# polygon corners. TextFlux edits that region inside a bounded context crop.
# The target reference is evaluation-only and is never supplied to the model.
MASK_PROTOCOL = "source_context_letterbox_1024_v3"
MASK_PADDING_FRACTION = 0.10
MASK_MIN_PADDING_PIXELS = 4
CONTEXT_WIDTH_FACTOR = 3.0
CONTEXT_HEIGHT_FACTOR = 6.0
CONTEXT_MIN_SIDE = 256
CANVAS_SIZE = 1024
MAX_COMBINED_PIXELS = 1024 * 1280
# VAE tiling is applied consistently, not only to failing samples.
VAE_TILING = True
PREPARED_FILES = (
    "source.png", "source_crop.png", "target_reference.png", "mask.png",
    "mask_overlay.png", "words.txt",
)

# Automatic evaluator.  This is the same Arabic PP-OCRv5 recognition model
# used in Stage 4.  It is an OCR proxy, not a replacement for a native reader.
OCR_MODEL = "arabic_PP-OCRv5_mobile_rec"
OCR_VERSION = "PP-OCRv5"
OCR_MIN_READABLE_CONFIDENCE = 0.35

REQUIRED_OUTPUTS = (
    "result.png",
    "crop.png",
    "mask.png",
    "ori.png",
    "rendered.png",
    "words.txt",
    "edited_region.png",
    "generated_context.png",
    "run.json",
)

REVIEW_FIELDS = (
    "pair_id",
    "target_text",
    "seed",
    "output_path",
    "reference_path",
    "output_exact_yes_no",
    "output_readable_yes_no",
    "dots_correct_yes_no_uncertain",
    "joins_correct_yes_no_uncertain",
    "visual_quality_1_to_5",
    "notes",
)

RUN_FIELDS = (
    "pair_id",
    "target_text",
    "seed",
    "status",
    "output_dir",
    "output_path",
    "seconds",
    "finished_utc",
    "error",
)

AUTO_FIELDS = (
    "pair_id",
    "target_text",
    "seed",
    "crop_sha256",
    "reference_sha256",
    "ocr_model",
    "ocr_prediction",
    "ocr_confidence",
    "ocr_status",
    "exact_match",
    "readable_proxy",
    "dots_proxy",
    "joins_proxy",
    "character_errors",
    "target_characters",
    "character_error_rate",
    "reference_global_ssim",
    "reference_psnr_db",
    "candidates_json",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def write_json(path: Path, value: object) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_csv(path: Path, fieldnames: Iterable[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=tuple(fieldnames), extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def atomic_save_png(image: Image.Image, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".partial.png")
    image.save(temporary, format="PNG")
    os.replace(temporary, destination)


def relative(path: Path, repo: Path) -> str:
    try:
        return path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def resolve_repo_path(repo: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repo / path


def stage_paths(repo: Path) -> dict[str, Path]:
    root = repo / STAGE8_DIR
    return {
        "root": root,
        "inputs": root / "inputs",
        "outputs": root / "outputs",
        "contacts": root / "contact_sheets",
        "experiment": root / "experiment.json",
        "runtime_lock": root / "runtime_lock.json",
        "run_manifest": root / "run_manifest.csv",
        "review": root / "review.csv",
        "automatic_review": root / "automatic_review.csv",
        "spot_check": root / "optional_spot_check.csv",
        "ocr_status": root / "automatic_evaluation_status.txt",
        "ocr_log": root / "automatic_evaluation.log",
        "ocr_error": root / "automatic_evaluation_error.txt",
        "metrics": root / "baseline_metrics.json",
        "summary": root / "stage8_summary.txt",
    }


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def verify_image(path: Path, expected_hash: str, label: str) -> tuple[int, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    if expected_hash and sha256_file(path) != expected_hash:
        raise RuntimeError(
            f"{label} changed after Stage 7 was locked: {path}\n"
            "Rerun the Stage 7 audit; do not continue with a changed dataset."
        )
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return image.size
    except Exception as exc:
        raise RuntimeError(f"Cannot read {label} {path}: {exc}") from exc


def load_locked_stage7(repo: Path) -> tuple[dict, dict, list[dict[str, str]]]:
    prepared = repo / STAGE7_PREPARED
    lock_path = prepared / "dataset_lock.json"
    audit_path = prepared / "audit_summary.json"
    report_path = prepared / "stage7_summary.txt"
    manifest_path = prepared / STAGE7_MANIFEST
    missing = [
        str(path)
        for path in (lock_path, audit_path, report_path, manifest_path)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Stage 8 requires the completed Stage 7 files below:\n"
            + "\n".join(missing)
            + "\nFinish Stage 7 before starting Stage 8."
        )

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    report_text = report_path.read_text(encoding="utf-8", errors="replace")
    if "PASS: the Arabic dataset" not in report_text:
        raise RuntimeError(
            f"Stage 7 has not reported PASS: {report_path}\n"
            "Run: python stage7_textflux.py report"
        )
    if audit.get("errors") != 0 or not audit.get("ready_to_lock"):
        raise RuntimeError("Stage 7 audit is not locked and error-free.")
    if not str(lock.get("schema", "")).startswith("textflux-arabic-stage7-lock-v"):
        raise RuntimeError(f"Unsupported Stage 7 lock schema: {lock.get('schema')!r}")

    fields, rows = read_csv_rows(manifest_path)
    required_fields = {
        "pair_id",
        "official_split",
        "research_split",
        "source_crop",
        "target_crop",
        "full_scene",
        "source_text",
        "target_text",
        "source_sha256",
        "target_sha256",
        "target_nfc",
    }
    absent = sorted(required_fields.difference(fields))
    if absent:
        raise ValueError(
            f"{manifest_path} is missing required columns: {', '.join(absent)}"
        )
    expected_count = int(lock.get("core_test_size", -1))
    if expected_count < 1 or len(rows) != expected_count:
        raise RuntimeError(
            f"Stage 7 lock expects {expected_count} core pairs, but {manifest_path} "
            f"contains {len(rows)}."
        )

    pair_ids: set[str] = set()
    for index, row in enumerate(rows, start=2):
        pair_id = row["pair_id"].strip()
        if not pair_id or pair_id in pair_ids:
            raise ValueError(f"Invalid or duplicate pair_id on manifest row {index}: {pair_id!r}")
        pair_ids.add(pair_id)
        if row["official_split"].strip() != "eval" or row["research_split"].strip() != "test":
            raise RuntimeError(
                f"{pair_id} is not in the locked official evaluation/test split."
            )
        target = unicodedata.normalize("NFC", row["target_text"].strip())
        if not target:
            raise ValueError(f"{pair_id} has an empty target label.")
        if "\n" in target or "\r" in target:
            raise ValueError(f"{pair_id} is not a single-line target: {target!r}")
        if row["target_nfc"] and target != row["target_nfc"].strip():
            raise RuntimeError(f"NFC target mismatch for {pair_id}.")
        row["target_text"] = target

        source = resolve_repo_path(repo, row["source_crop"])
        target_path = resolve_repo_path(repo, row["target_crop"])
        source_size = verify_image(source, row["source_sha256"], "source crop")
        target_size = verify_image(target_path, row["target_sha256"], "target reference")
        if source_size[0] < 8 or source_size[1] < 8:
            raise RuntimeError(f"Source crop is too small for {pair_id}: {source_size}")
        if target_size[0] < 8 or target_size[1] < 8:
            raise RuntimeError(f"Target crop is too small for {pair_id}: {target_size}")

    return lock, audit, rows


def expected_output_folder(paths: dict[str, Path], pair_id: str) -> Path:
    return paths["outputs"] / pair_id / f"seed_{SEED}"


def output_complete(folder: Path) -> bool:
    return all((folder / name).is_file() for name in REQUIRED_OUTPUTS)


def experiment_value(
    repo: Path, lock: dict, rows: list[dict[str, str]]
) -> dict:
    prepared = repo / STAGE7_PREPARED
    manifest = prepared / STAGE7_MANIFEST
    lock_path = prepared / "dataset_lock.json"
    return {
        "schema": "textflux-arabic-stage8-baseline-v3-context",
        "stage": 8,
        "purpose": "pretrained TextFlux-LoRA Arabic baseline under fixed context preprocessing",
        "training_performed": False,
        "dataset": lock.get("dataset", "STIPLAR Arabic"),
        "dataset_fingerprint_sha256": lock.get("fingerprint_sha256"),
        "stage7_lock_sha256": sha256_file(lock_path),
        "manifest": relative(manifest, repo),
        "manifest_sha256": sha256_file(manifest),
        "pair_count": len(rows),
        "model_engine": ENGINE_FILE.as_posix(),
        "checkpoint": CHECKPOINT_FILE.as_posix(),
        "font": FONT_FILE.as_posix(),
        "seed": SEED,
        "steps": STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "mask_protocol": MASK_PROTOCOL,
        "mask_padding_fraction": MASK_PADDING_FRACTION,
        "mask_min_padding_pixels": MASK_MIN_PADDING_PIXELS,
        "preprocessing": preprocessing_settings(),
        "vae_tiling": VAE_TILING,
        "model_input": "bounded source context + transformed source mask + target_text",
        "reference_use": "target_crop is evaluation-only and never passed to TextFlux",
    }


def preprocessing_settings() -> dict:
    return {
        "protocol": MASK_PROTOCOL,
        "context_width_factor": CONTEXT_WIDTH_FACTOR,
        "context_height_factor": CONTEXT_HEIGHT_FACTOR,
        "minimum_context_side": CONTEXT_MIN_SIDE,
        "canvas_size": CANVAS_SIZE,
        "resize": "aspect_preserving_lanczos_then_edge_letterbox",
        "mask_resize": "polygon_rasterized_in_input_coordinates",
        "mask_padding_fraction": MASK_PADDING_FRACTION,
        "mask_min_padding_pixels": MASK_MIN_PADDING_PIXELS,
    }


def create_or_validate_experiment(path: Path, value: dict) -> None:
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != value:
            raise RuntimeError(
                f"Stage 8 protocol or locked Stage 7 data changed: {path}\n"
                "Preserve the existing Stage 8 folder. Investigate the change before "
                "starting a new experiment directory."
            )
    else:
        write_json(path, value)


FULL_SCENE_ANNOTATION_CACHE: dict[Path, dict[str, dict]] = {}


def read_full_scene_annotations(path: Path) -> dict[str, dict]:
    """Parse: crop.png text full.jpg x1 y1 ... x4 y4."""
    cached = FULL_SCENE_ANNOTATION_CACHE.get(path)
    if cached is not None:
        return cached
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing STIPLAR source-region metadata: {path}\n"
            "Stage 8 requires i_s_full.txt for the corrected mask protocol."
        )
    mapping: dict[str, dict] = {}
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), start=1
    ):
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) < 11:
            raise ValueError(f"Malformed {path}:{line_number}: {line!r}")
        crop_name = parts[0]
        full_name = parts[-9]
        try:
            coordinates = [float(value) for value in parts[-8:]]
        except ValueError as exc:
            raise ValueError(
                f"Invalid polygon coordinates in {path}:{line_number}: {line!r}"
            ) from exc
        text_value = " ".join(parts[1:-9])
        points = [
            [coordinates[index], coordinates[index + 1]]
            for index in range(0, 8, 2)
        ]
        record = {
            "crop_name": crop_name,
            "source_text": text_value,
            "full_scene_name": full_name,
            "polygon": points,
            "annotation_file": str(path),
            "annotation_line": line_number,
        }
        if crop_name in mapping:
            raise ValueError(f"Duplicate crop {crop_name!r} in {path}")
        mapping[crop_name] = record
        mapping.setdefault(Path(crop_name).stem, record)
    FULL_SCENE_ANNOTATION_CACHE[path] = mapping
    return mapping


def source_region(repo: Path, row: dict[str, str]) -> dict:
    source = resolve_repo_path(repo, row["source_crop"])
    group = source.parent.parent
    annotation_file = group / "i_s_full.txt"
    annotations = read_full_scene_annotations(annotation_file)
    annotation = annotations.get(source.name) or annotations.get(source.stem)
    if annotation is None:
        raise RuntimeError(
            f"No i_s_full.txt record for {source.name} in {annotation_file}"
        )
    full_scene = resolve_repo_path(repo, row["full_scene"])
    if not full_scene.is_file():
        fallback = group / "i_full" / annotation["full_scene_name"]
        if fallback.is_file():
            full_scene = fallback
        else:
            raise FileNotFoundError(
                f"Missing full scene for {row['pair_id']}: {full_scene}; "
                f"annotation names {fallback}"
            )
    if full_scene.stem != Path(annotation["full_scene_name"]).stem:
        raise RuntimeError(
            f"Full-scene mismatch for {row['pair_id']}: manifest={full_scene.name}; "
            f"i_s_full.txt={annotation['full_scene_name']}"
        )
    with Image.open(full_scene) as image:
        scene_size = image.size
    points = annotation["polygon"]
    if not all(math.isfinite(v) for point in points for v in point):
        raise ValueError(f"Non-finite source coordinates: {row['pair_id']}")
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Empty source polygon for {row['pair_id']}: {points}")
    if left < 0 or top < 0 or right > scene_size[0] or bottom > scene_size[1]:
        raise RuntimeError(
            f"Source polygon is outside {full_scene.name} size {scene_size}: {points}"
        )
    pad_x = max(MASK_MIN_PADDING_PIXELS, round(width * MASK_PADDING_FRACTION))
    pad_y = max(MASK_MIN_PADDING_PIXELS, round(height * MASK_PADDING_FRACTION))
    center_x = (left + right) / 2
    center_y = (top + bottom) / 2
    scale_x = (width + 2 * pad_x) / width
    scale_y = (height + 2 * pad_y) / height
    padded_points = [
        [
            max(0, min(scene_size[0], round(center_x + (x - center_x) * scale_x))),
            max(0, min(scene_size[1], round(center_y + (y - center_y) * scale_y))),
        ]
        for x, y in points
    ]
    padded_xs = [point[0] for point in padded_points]
    padded_ys = [point[1] for point in padded_points]
    crop_bbox = [
        max(0, int(min(padded_xs))),
        max(0, int(min(padded_ys))),
        min(scene_size[0], int(max(padded_xs))),
        min(scene_size[1], int(max(padded_ys))),
    ]
    if crop_bbox[2] <= crop_bbox[0] or crop_bbox[3] <= crop_bbox[1]:
        raise RuntimeError(f"Empty padded crop for {row['pair_id']}: {crop_bbox}")
    return {
        **annotation,
        "full_scene": full_scene,
        "scene_size": scene_size,
        "padded_polygon": padded_points,
        "crop_bbox": crop_bbox,
        "source_bbox": [int(left), int(top), int(right), int(bottom)],
    }


def context_geometry(region: dict) -> dict:
    """Transform full-scene coordinates into one bounded model canvas.

    Only source geometry determines this window; target pixels/geometry are
    never consulted. Shift a window at borders rather than dropping its center.
    """
    scene_w, scene_h = region["scene_size"]
    left, top, right, bottom = region["crop_bbox"]
    width = min(scene_w, max(CONTEXT_MIN_SIDE,
                            math.ceil((right - left) * CONTEXT_WIDTH_FACTOR)))
    height = min(scene_h, max(CONTEXT_MIN_SIDE,
                             math.ceil((bottom - top) * CONTEXT_HEIGHT_FACTOR)))
    x = max(0, min(scene_w - width, math.floor((left + right - width) / 2)))
    y = max(0, min(scene_h - height, math.floor((top + bottom - height) / 2)))
    scale = CANVAS_SIZE / max(width, height)
    resized_w = max(1, min(CANVAS_SIZE, round(width * scale)))
    resized_h = max(1, min(CANVAS_SIZE, round(height * scale)))
    pad_x = (CANVAS_SIZE - resized_w) // 2
    pad_y = (CANVAS_SIZE - resized_h) // 2
    sx, sy = resized_w / width, resized_h / height
    polygon = [[(px - x) * sx + pad_x, (py - y) * sy + pad_y]
               for px, py in region["padded_polygon"]]
    return {
        "context_bbox_full_scene": [x, y, x + width, y + height],
        "context_original_size": [width, height],
        "resized_context_size": [resized_w, resized_h],
        "context_content_bbox": [pad_x, pad_y, pad_x + resized_w, pad_y + resized_h],
        "scale_xy": [sx, sy],
        "padding_xy": [pad_x, pad_y],
        "input_size": [CANVAS_SIZE, CANVAS_SIZE],
        "input_edit_polygon": polygon,
    }


def edge_letterbox(image: Image.Image, geometry: dict) -> Image.Image:
    """Preserve aspect ratio and extend boundary pixels through padding."""
    width, height = geometry["resized_context_size"]
    x, y = geometry["padding_xy"]
    resized = image.resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE))
    canvas.paste(resized, (x, y))
    if x:
        canvas.paste(resized.crop((0, 0, 1, height)).resize((x, height)), (0, y))
    if CANVAS_SIZE > x + width:
        canvas.paste(resized.crop((width - 1, 0, width, height)).resize(
            (CANVAS_SIZE - x - width, height)), (x + width, y))
    if y:
        canvas.paste(canvas.crop((0, y, CANVAS_SIZE, y + 1)).resize(
            (CANVAS_SIZE, y)), (0, 0))
    if CANVAS_SIZE > y + height:
        canvas.paste(canvas.crop((0, y + height - 1, CANVAS_SIZE, y + height)).resize(
            (CANVAS_SIZE, CANVAS_SIZE - y - height)), (0, y + height))
    return canvas


def prepare_one_input(
    repo: Path, paths: dict[str, Path], row: dict[str, str]
) -> bool:
    pair_id = row["pair_id"]
    folder = paths["inputs"] / pair_id
    folder.mkdir(parents=True, exist_ok=True)
    source_crop = resolve_repo_path(repo, row["source_crop"])
    reference = resolve_repo_path(repo, row["target_crop"])
    region = source_region(repo, row)
    full_scene: Path = region["full_scene"]

    full_scene_hash = sha256_file(full_scene)
    fingerprint = {
        "preprocessing": preprocessing_settings(),
        "pair_id": pair_id,
        "source_text": row.get("source_text", ""),
        "target_text": row["target_text"],
        "source_crop_manifest_path": row["source_crop"],
        "full_scene_manifest_path": relative(full_scene, repo),
        "target_reference_manifest_path": row["target_crop"],
        "source_crop_sha256": row["source_sha256"],
        "full_scene_sha256": full_scene_hash,
        "target_reference_sha256": row["target_sha256"],
        "full_scene_size": list(region["scene_size"]),
        "source_polygon": region["polygon"],
        "padded_edit_polygon": region["padded_polygon"],
        "source_bbox": region["source_bbox"],
        "edit_bbox_full_scene": region["crop_bbox"],
        "source_annotation_file": relative(Path(region["annotation_file"]), repo),
        "source_annotation_line": region["annotation_line"],
        "mask_protocol": MASK_PROTOCOL,
        "target_reference_is_model_input": False,
    }
    metadata_path = folder / "input.json"
    if metadata_path.is_file():
        old = json.loads(metadata_path.read_text(encoding="utf-8"))
        if old.get("fingerprint") != fingerprint:
            raise RuntimeError(
                f"Input/protocol changed for {pair_id}. Preserve this experiment; "
                "use a new output directory instead of mixing results."
            )
        hashes = old.get("prepared_sha256", {})
        if all((folder / name).is_file() and sha256_file(folder / name) == hashes.get(name)
               for name in PREPARED_FILES):
            return False

    geometry = context_geometry(region)
    with Image.open(full_scene) as image:
        context = image.crop(tuple(geometry["context_bbox_full_scene"])).convert("RGB")
    scene_rgb = edge_letterbox(context, geometry)
    mask = Image.new("L", scene_rgb.size, 0)
    # Pixel coordinates must remain inside the actual context, not the padding.
    x0, y0, x1, y1 = geometry["context_content_bbox"]
    points = [(max(x0, min(x1 - 1, round(x))), max(y0, min(y1 - 1, round(y))))
              for x, y in geometry["input_edit_polygon"]]
    ImageDraw.Draw(mask).polygon(points, fill=255)
    bbox = mask.getbbox()
    if bbox is None or min(bbox[2] - bbox[0], bbox[3] - bbox[1]) < 2:
        raise RuntimeError(f"Source mask vanished during resizing: {pair_id}")
    atomic_save_png(scene_rgb, folder / "source.png")
    atomic_copy(source_crop, folder / "source_crop.png")
    atomic_copy(reference, folder / "target_reference.png")
    atomic_save_png(mask.convert("RGB"), folder / "mask.png")
    tinted = Image.blend(scene_rgb, Image.new("RGB", scene_rgb.size, "red"), 0.48)
    atomic_save_png(Image.composite(tinted, scene_rgb, mask), folder / "mask_overlay.png")
    atomic_text(folder / "words.txt", row["target_text"] + "\n")
    metadata = {
        **fingerprint,
        **geometry,
        "fingerprint": fingerprint,
        "scene_size": list(scene_rgb.size),
        "edited_region_bbox": list(bbox),
        "prepared_sha256": {name: sha256_file(folder / name) for name in PREPARED_FILES},
    }
    write_json(folder / "input.json", metadata)
    return True


def prepare_review(
    repo: Path, paths: dict[str, Path], rows: list[dict[str, str]]
) -> None:
    previous: dict[str, dict[str, str]] = {}
    if paths["review"].is_file():
        fields, old_rows = read_csv_rows(paths["review"])
        if fields != list(REVIEW_FIELDS):
            raise ValueError(
                f"Keep review.csv columns exactly as created: {REVIEW_FIELDS}"
            )
        previous = {row["pair_id"]: row for row in old_rows if row.get("pair_id")}

    review_rows = []
    for row in rows:
        pair_id = row["pair_id"]
        old = previous.get(pair_id, {})
        output = expected_output_folder(paths, pair_id) / "edited_region.png"
        reference = paths["inputs"] / pair_id / "target_reference.png"
        item = {
            "pair_id": pair_id,
            "target_text": row["target_text"],
            "seed": str(SEED),
            "output_path": relative(output, repo),
            "reference_path": relative(reference, repo),
        }
        for field in REVIEW_FIELDS[5:]:
            item[field] = old.get(field, "")
        review_rows.append(item)
    write_csv(paths["review"], REVIEW_FIELDS, review_rows)


def output_status(folder: Path) -> tuple[str, dict]:
    if output_complete(folder):
        try:
            metadata = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        except Exception:
            metadata = {}
        return "complete", metadata
    error_path = folder / "error.json"
    if error_path.is_file():
        try:
            return "failed", json.loads(error_path.read_text(encoding="utf-8"))
        except Exception:
            return "failed", {"error": "Unreadable error.json"}
    if folder.exists() and any(folder.iterdir()):
        return "partial", {}
    return "pending", {}


def refresh_run_manifest(
    repo: Path, paths: dict[str, Path], rows: list[dict[str, str]]
) -> list[dict]:
    output_rows = []
    for row in rows:
        folder = expected_output_folder(paths, row["pair_id"])
        status, metadata = output_status(folder)
        output_rows.append({
            "pair_id": row["pair_id"],
            "target_text": row["target_text"],
            "seed": SEED,
            "status": status,
            "output_dir": relative(folder, repo),
            "output_path": relative(folder / "edited_region.png", repo),
            "seconds": metadata.get("seconds", ""),
            "finished_utc": metadata.get("finished_utc", ""),
            "error": metadata.get("error", ""),
        })
    write_csv(paths["run_manifest"], RUN_FIELDS, output_rows)
    return output_rows


def prepare(repo: Path) -> tuple[dict[str, Path], dict, list[dict[str, str]]]:
    lock, _audit, rows = load_locked_stage7(repo)
    paths = stage_paths(repo)
    paths["root"].mkdir(parents=True, exist_ok=True)
    paths["inputs"].mkdir(parents=True, exist_ok=True)
    paths["outputs"].mkdir(parents=True, exist_ok=True)
    create_or_validate_experiment(
        paths["experiment"], experiment_value(repo, lock, rows)
    )
    rebuilt = 0
    for index, row in enumerate(rows, start=1):
        rebuilt += prepare_one_input(repo, paths, row)
        if index % 25 == 0 or index == len(rows):
            print(f"Checked inputs {index}/{len(rows)}; built/repaired {rebuilt}; "
                  f"reused {index - rebuilt}", flush=True)
    prepare_review(repo, paths, rows)
    statuses = refresh_run_manifest(repo, paths, rows)
    completed = sum(row["status"] == "complete" for row in statuses)
    failed = sum(row["status"] == "failed" for row in statuses)
    print("Stage 8 folder:", paths["root"], flush=True)
    print("Locked baseline pairs:", len(rows), flush=True)
    print(f"Generated: {completed}/{len(rows)}; failed: {failed}", flush=True)
    print("Review CSV:", paths["review"], flush=True)
    return paths, lock, rows


def validate_runtime_files(repo: Path) -> dict[str, Path]:
    runtime_files = {
        "engine": repo / ENGINE_FILE,
        "checkpoint": repo / CHECKPOINT_FILE,
        "font": repo / FONT_FILE,
    }
    missing = [str(path) for path in runtime_files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required unchanged TextFlux runtime files are missing:\n"
            + "\n".join(missing)
        )
    source_text = runtime_files["engine"].read_text(encoding="utf-8")
    if "weights/textflux-lora-beta" not in source_text:
        raise RuntimeError(
            f"{runtime_files['engine']} is not configured for "
            "weights/textflux-lora-beta."
        )
    if "def process_normal_mode" not in source_text:
        raise RuntimeError(
            f"{runtime_files['engine']} has no process_normal_mode function."
        )
    if not features.check("raqm"):
        raise RuntimeError(
            "Pillow was built without Raqm. Arabic glyph shaping would be invalid. "
            "Use the same arabic_textflux environment that passed Stage 6."
        )
    return runtime_files


def generation_code_sha256() -> str:
    """Fingerprint code outside evaluator, preview, and lock-only updates.

    Used ONLY to admit the known published context-v3 script after this CPU
    evaluator/preview patches. Preprocessing or generation changes block reuse.
    """
    import ast

    excluded = {
        "create_or_validate_runtime_lock", "generation_code_sha256",
        "ocr_worker", "run_automatic_evaluation", "make_report",
        "make_output_mask_previews",
    }
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body
                 if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 or node.name not in excluded]
    # Python 3.12 added empty type_params fields. Normalize these so the
    # fingerprint also agrees on the cluster's Python 3.11 interpreter.
    for node in ast.walk(tree):
        if "type_params" in node._fields and not getattr(node, "type_params", []):
            node._fields = tuple(field for field in node._fields if field != "type_params")
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def create_or_validate_runtime_lock(
    path: Path, runtime_files: dict[str, Path], torch_module
) -> dict:
    value = {
        "schema": "textflux-arabic-stage8-runtime-v3-context",
        "stage8_script_sha256": sha256_file(Path(__file__)),
        "engine_sha256": sha256_file(runtime_files["engine"]),
        "checkpoint_sha256": sha256_file(runtime_files["checkpoint"]),
        "font_sha256": sha256_file(runtime_files["font"]),
        "seed": SEED,
        "steps": STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "mask_protocol": MASK_PROTOCOL,
        "preprocessing": preprocessing_settings(),
        "vae_tiling": VAE_TILING,
        "python_version": sys.version.split()[0],
        "torch_version": str(torch_module.__version__),
        "cuda_version": str(torch_module.version.cuda),
    }
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != value:
            # Exact released v3 file, allowing LF/CRLF and an optional final
            # newline. Do not bypass a different engine, checkpoint or runtime.
            known_context_v3_scripts = {
                "798b9f4fe47a921581b73feb78ddb920b7cd9b0e5d0754d121c4dc8bfe057f1d",
                "96161af0fd6ea4ae79d889ea4e8602480569cc24d8ecc78cb35aa8f4e49b76b2",
                "30ea0560f6f0043251c8691caea62b85540ed8cf5756da4525265040ffc0dcd7",
                "9938f27dff7bbb7e0ba74123e0a5ad9336a9ba4662878ed3b08876913130e751",
                # Published CPU-OCR correction, also with LF/CRLF variants.
                "12bea2953cd4211b582f8749947d3900052710c2b145617003d7ce2f9d65fbe3",
                "a27a59fd305d9f6c2f2de536680e6c8124bd7f67ec176e72cd8b40947dbf7ba9",
                "586cffa421d84aa5cb1043983b07a14bb24254904ef660d8c5a92c9a5f27c2b0",
                "70556c1f8659d325105cfdf645745d45ba0e24b056c4ea373c43a98698cc6b79",
            }
            old_settings = {k: v for k, v in old.items() if k != "stage8_script_sha256"}
            new_settings = {k: v for k, v in value.items() if k != "stage8_script_sha256"}
            expected_generation = "a6b56954241189a921e5e4dec96b5d99fabc10d45c3086febe4036497c1fc590"
            if (old.get("stage8_script_sha256") in known_context_v3_scripts
                    and old_settings == new_settings
                    and generation_code_sha256() == expected_generation):
                write_json(path.parent / "non_model_update.json", {
                    "reason": "CPU OCR compatibility and red-mask previews; generation code verified unchanged",
                    "original_runtime_lock_sha256": sha256_file(path),
                    "original_script_sha256": old["stage8_script_sha256"],
                    "executing_script_sha256": value["stage8_script_sha256"],
                    "generation_code_sha256": expected_generation,
                })
                print("Compatible evaluator/preview update: keeping existing generated images and lock.", flush=True)
                return old
            raise RuntimeError(
                f"The Stage 8 engine, weights, font, settings, or runtime changed: {path}\n"
                "Do not mix different runtimes in one baseline folder."
            )
    else:
        write_json(path, value)
    return value


def load_engine(source: Path):
    spec = importlib.util.spec_from_file_location("stage8_textflux_engine", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import TextFlux engine: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "process_normal_mode", None)):
        raise RuntimeError("TextFlux engine has no callable process_normal_mode.")
    return module


def save_pil_atomically(image: Image.Image, path: Path) -> None:
    temporary = path.with_name(path.stem + ".partial.png")
    image.save(temporary, format="PNG")
    os.replace(temporary, path)


def mapped_result_bbox(bbox, input_size, rendered_height, result_size) -> tuple:
    """Map a model-input bbox through the actual combined-image transform.

    The glyph strip is above the scene. Mapping through the full result avoids
    treating a rounded strip boundary as if it were an exact scene resize.
    """
    iw, ih = input_size
    rw, rh = result_size
    sx, sy = rw / iw, rh / (ih + rendered_height)
    left, top, right, bottom = bbox
    mapped = (max(0, math.floor(left * sx)),
              max(0, math.floor((top + rendered_height) * sy)),
              min(rw, math.ceil(right * sx)),
              min(rh, math.ceil((bottom + rendered_height) * sy)))
    if mapped[2] <= mapped[0] or mapped[3] <= mapped[1]:
        raise RuntimeError(f"Empty output crop: {mapped}")
    return mapped


def configure_engine(engine):
    """Add bounded-input checks and VAE tiling without editing the engine file."""
    loader = getattr(engine, "load_flux_pipeline", None)
    inference = getattr(engine, "run_inference", None)
    if not callable(loader) or not callable(inference):
        raise RuntimeError(
            "This TextFlux engine must expose load_flux_pipeline and run_inference. "
            "Keep the Stage 6 engine; do not replace it with an unrelated version."
        )
    configured = set()

    def load_with_tiling():
        pipe = loader()
        if id(pipe) not in configured:
            if VAE_TILING:
                enable = getattr(pipe.vae, "enable_tiling", None)
                if not callable(enable):
                    raise RuntimeError("This VAE does not support enable_tiling().")
                enable()
            configured.add(id(pipe))
            print("TextFlux pipeline ready; VAE tiling enabled.", flush=True)
        return pipe

    def bounded_inference(image_input, mask_input, *args, **kwargs):
        if isinstance(image_input, (str, Path)):
            with Image.open(image_input) as image:
                size = image.size
        else:
            size = image_input.size
        width, height = size
        if width > CANVAS_SIZE or width * height > MAX_COMBINED_PIXELS:
            raise RuntimeError(f"Combined TextFlux input exceeds memory policy: {size}")
        print(f"Combined model input: {width}x{height} "
              f"({width * height / 1e6:.2f} MP)", flush=True)
        return inference(image_input, mask_input, *args, **kwargs)

    engine.load_flux_pipeline = load_with_tiling
    engine.run_inference = bounded_inference


def run_gpu(
    repo: Path,
    paths: dict[str, Path],
    rows: list[dict[str, str]],
    limit: int | None,
    fail_fast: bool,
) -> None:
    if Path(sys.prefix).name != CONDA_ENV_NAME:
        raise RuntimeError(
            f"Activate {CONDA_ENV_NAME}; current Python is {sys.executable}"
        )
    runtime_files = validate_runtime_files(repo)
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is missing from arabic_textflux.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError(
            "No NVIDIA GPU is visible. Submit sbatch_my_script8.slurm instead of "
            "running Stage 8 inference on the login node."
        )
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The allocated GPU does not support TextFlux BF16 inference.")

    runtime_lock = create_or_validate_runtime_lock(
        paths["runtime_lock"], runtime_files, torch
    )
    runtime_lock_hash = sha256_file(paths["runtime_lock"])
    selected = rows if limit is None else rows[:limit]
    pending = [
        row
        for row in selected
        if not output_complete(expected_output_folder(paths, row["pair_id"]))
    ]
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print(
        f"Selected {len(selected)}/{len(rows)}; complete "
        f"{len(selected) - len(pending)}; pending {len(pending)}",
        flush=True,
    )
    if not pending:
        refresh_run_manifest(repo, paths, rows)
        make_contact_sheets(repo, paths, rows)
        print("Nothing to generate for this limit.", flush=True)
        return

    engine = load_engine(runtime_files["engine"])
    configure_engine(engine)
    active_folder: Path | None = None
    active_input_metadata: dict | None = None

    def save_results(result, crop, mask, scene, rendered, words_file, mode):
        if active_folder is None or active_input_metadata is None:
            raise RuntimeError("No active Stage 8 output folder.")
        if mode != "singleline" or list(scene.size) != active_input_metadata["input_size"]:
            raise RuntimeError("Unexpected TextFlux scene geometry or mode; cannot score crops.")
        if result.width * result.height > MAX_COMBINED_PIXELS:
            raise RuntimeError(f"Unexpected output size: {result.size}")
        canvas_bbox = mapped_result_bbox(
            (0, 0, scene.width, scene.height), scene.size, rendered.height, result.size
        )
        crop = result.crop(canvas_bbox)
        active_folder.mkdir(parents=True, exist_ok=True)
        save_pil_atomically(result, active_folder / "result.png")
        save_pil_atomically(crop, active_folder / "crop.png")
        save_pil_atomically(mask, active_folder / "mask.png")
        save_pil_atomically(scene, active_folder / "ori.png")
        save_pil_atomically(rendered, active_folder / "rendered.png")
        output_bbox = mapped_result_bbox(
            active_input_metadata["edited_region_bbox"],
            scene.size, rendered.height, result.size,
        )
        save_pil_atomically(
            result.crop(output_bbox), active_folder / "edited_region.png"
        )
        context_bbox = mapped_result_bbox(
            active_input_metadata["context_content_bbox"],
            scene.size, rendered.height, result.size,
        )
        save_pil_atomically(result.crop(context_bbox), active_folder / "generated_context.png")
        temporary_words = active_folder / "words.txt.partial"
        shutil.copyfile(words_file, temporary_words)
        os.replace(temporary_words, active_folder / "words.txt")
        print("Saved TextFlux files:", active_folder, "mode:", mode, flush=True)

    engine.save_results = save_results
    failures: list[str] = []
    for index, row in enumerate(selected, start=1):
        pair_id = row["pair_id"]
        folder = expected_output_folder(paths, pair_id)
        if output_complete(folder):
            print(f"SKIP {index}/{len(selected)}: {pair_id}", flush=True)
            continue
        active_folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        input_folder = paths["inputs"] / pair_id
        active_input_metadata = json.loads(
            (input_folder / "input.json").read_text(encoding="utf-8")
        )
        started = time.monotonic()
        started_utc = utc_now()
        print(
            f"RUN {index}/{len(selected)}: {pair_id} -> {row['target_text']}",
            flush=True,
        )
        torch.cuda.reset_peak_memory_stats()
        try:
            # No autograd graph should be retained across images.
            with torch.inference_mode():
                engine.process_normal_mode(
                    str(input_folder / "source.png"),
                    str(input_folder / "mask.png"),
                    str(input_folder / "words.txt"),
                    STEPS,
                    GUIDANCE_SCALE,
                    SEED,
                )
            core_outputs = REQUIRED_OUTPUTS[:-1]
            missing = [name for name in core_outputs if not (folder / name).is_file()]
            if missing:
                raise RuntimeError(
                    "TextFlux returned without saving: " + ", ".join(missing)
                )
            elapsed = round(time.monotonic() - started, 3)
            metadata = {
                "schema": "textflux-arabic-stage8-run-v3-context",
                "pair_id": pair_id,
                "target_text": row["target_text"],
                "seed": SEED,
                "steps": STEPS,
                "guidance_scale": GUIDANCE_SCALE,
                "mask_protocol": MASK_PROTOCOL,
                "source_polygon": active_input_metadata["source_polygon"],
                "padded_edit_polygon": active_input_metadata["padded_edit_polygon"],
                "edited_region_bbox": active_input_metadata["edited_region_bbox"],
                "context_bbox_full_scene": active_input_metadata["context_bbox_full_scene"],
                "input_size": active_input_metadata["input_size"],
                "input_metadata_sha256": sha256_file(input_folder / "input.json"),
                "peak_gpu_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "started_utc": started_utc,
                "finished_utc": utc_now(),
                "seconds": elapsed,
                "runtime_lock_sha256": runtime_lock_hash,
                "runtime": runtime_lock,
                "output_sha256": {
                    name: sha256_file(folder / name) for name in core_outputs
                },
            }
            write_json(folder / "run.json", metadata)
            error_path = folder / "error.json"
            if error_path.exists():
                error_path.unlink()
            print(f"DONE {pair_id} in {elapsed:.1f} seconds", flush=True)
        except Exception as exc:
            elapsed = round(time.monotonic() - started, 3)
            failure = {
                "pair_id": pair_id,
                "target_text": row["target_text"],
                "started_utc": started_utc,
                "finished_utc": utc_now(),
                "seconds": elapsed,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            write_json(folder / "error.json", failure)
            failures.append(pair_id)
            print("FAILED", pair_id, failure["error"], file=sys.stderr, flush=True)
            if fail_fast or isinstance(exc, torch.cuda.OutOfMemoryError):
                refresh_run_manifest(repo, paths, rows)
                make_contact_sheets(repo, paths, rows)
                raise
        finally:
            gc.collect()
            torch.cuda.empty_cache()
            refresh_run_manifest(repo, paths, rows)

    make_contact_sheets(repo, paths, rows)
    if failures:
        raise RuntimeError(
            f"Stage 8 finished with {len(failures)} failed pair(s): "
            + ", ".join(failures[:10])
            + ". Inspect error.json in those output folders, then resubmit."
        )
    complete_total = sum(
        output_complete(expected_output_folder(paths, row["pair_id"])) for row in rows
    )
    print(f"Stage 8 generation now complete for {complete_total}/{len(rows)} pairs.")
    print("Inspect contact_sheets and run: python stage8_textflux.py report")


def fit_image(path: Path, width: int, height: int) -> Image.Image:
    panel = Image.new("RGB", (width, height), "#ededed")
    with Image.open(path) as image:
        copy = image.convert("RGB")
    copy.thumbnail((width - 12, height - 12), Image.Resampling.LANCZOS)
    panel.paste(copy, ((width - copy.width) // 2, (height - copy.height) // 2))
    return panel


def contact_fonts(repo: Path) -> tuple[ImageFont.ImageFont, ImageFont.ImageFont]:
    candidates = (repo / FONT_FILE, Path("DejaVuSans.ttf"))
    for candidate in candidates:
        try:
            return (
                ImageFont.truetype(str(candidate), 15),
                ImageFont.truetype(str(candidate), 23),
            )
        except OSError:
            continue
    default = ImageFont.load_default()
    return default, default


def make_contact_sheets(
    repo: Path, paths: dict[str, Path], rows: list[dict[str, str]]
) -> None:
    generated = [
        row
        for row in rows
        if output_complete(expected_output_folder(paths, row["pair_id"]))
    ]
    paths["contacts"].mkdir(parents=True, exist_ok=True)
    for old in paths["contacts"].glob("stage8_*.png"):
        old.unlink()
    if not generated:
        atomic_text(
            paths["contacts"] / "README.txt",
            "No Stage 8 generations exist yet. Submit sbatch_my_script8.slurm.\n",
        )
        return

    small, title_font = contact_fonts(repo)
    panel_w, panel_h = 260, 170
    gap, margin = 14, 16
    cards_per_page = 4
    card_w = 4 * panel_w + 5 * gap
    card_h = panel_h + 86
    banner_h = 72
    labels = (
        "source crop (i_s)",
        "context input + source mask",
        "generated edited region",
        "target reference (t_f)",
    )
    pages = (len(generated) + cards_per_page - 1) // cards_per_page
    for page in range(pages):
        page_rows = generated[page * cards_per_page:(page + 1) * cards_per_page]
        width = card_w + 2 * margin
        height = banner_h + len(page_rows) * (card_h + gap) + margin
        board = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(board)
        draw.text(
            (margin, 10),
            f"Stage 8 TextFlux Arabic context baseline — page {page + 1}/{pages}",
            fill="#111111",
            font=title_font,
        )
        draw.text(
            (margin, 43),
            f"Generated {len(generated)}/{len(rows)} | seed {SEED} | {STEPS} steps | guidance {GUIDANCE_SCALE}",
            fill="#333333",
            font=small,
        )
        for card_index, row in enumerate(page_rows):
            pair_id = row["pair_id"]
            y = banner_h + card_index * (card_h + gap)
            x = margin
            draw.rectangle(
                (x, y, x + card_w, y + card_h), outline="#a5a5a5", width=2
            )
            draw.text((x + gap, y + 8), pair_id, fill="#111111", font=small)
            target = row["target_text"]
            try:
                draw.text(
                    (x + card_w - gap, y + 8), target, anchor="ra",
                    direction="rtl", language="ar", fill="#111111", font=title_font,
                )
            except (TypeError, KeyError):
                draw.text((x + 380, y + 8), target, fill="#111111", font=title_font)

            input_folder = paths["inputs"] / pair_id
            output_folder = expected_output_folder(paths, pair_id)
            image_paths = (
                input_folder / "source_crop.png",
                input_folder / "mask_overlay.png",
                output_folder / "edited_region.png",
                input_folder / "target_reference.png",
            )
            for column, (label, image_path) in enumerate(zip(labels, image_paths)):
                px = x + gap + column * (panel_w + gap)
                py = y + 45
                draw.text((px, py), label, fill="#222222", font=small)
                board.paste(fit_image(image_path, panel_w, panel_h), (px, py + 23))
        board.save(paths["contacts"] / f"stage8_{page + 1:03d}.png")
    readme = (
        f"Generated {len(generated)} of {len(rows)} locked baseline pairs.\n"
        "Each card shows: source crop, context input and mask, generated edit crop, "
        "and target reference.\n"
        "The target reference was not used by the model.\n"
    )
    atomic_text(paths["contacts"] / "README.txt", readme)


def normalized_text(value: str) -> str:
    """NFC-normalize OCR text while preserving Arabic diacritics."""
    return unicodedata.normalize("NFC", " ".join(value.strip().split()))


def edit_distance(first: str, second: str) -> int:
    previous = list(range(len(second) + 1))
    for index, char_first in enumerate(first, start=1):
        current = [index]
        for other_index, char_second in enumerate(second, start=1):
            current.append(min(
                current[-1] + 1,
                previous[other_index] + 1,
                previous[other_index - 1] + (char_first != char_second),
            ))
        previous = current
    return previous[-1]


DOTLESS_TRANSLATION = str.maketrans({
    **{char: "ب" for char in "بتثنيىئ"},
    **{char: "ح" for char in "جحخ"},
    **{char: "د" for char in "دذ"},
    **{char: "ر" for char in "رز"},
    **{char: "س" for char in "سش"},
    **{char: "ص" for char in "صض"},
    **{char: "ط" for char in "طظ"},
    **{char: "ع" for char in "عغ"},
    "ة": "ه",
})


def dotless_proxy_text(value: str) -> str:
    return normalized_text(value).translate(DOTLESS_TRANSLATION)


def choose_ocr_text(results) -> tuple[str, float | None, list[dict]]:
    """Choose the highest-confidence Arabic OCR result without seeing target."""
    candidates: list[dict] = []
    for result in results:
        data = result.json
        data = data.get("res", data)
        texts = data.get("rec_texts", [])
        scores = data.get("rec_scores", [])
        for text_value, score in zip(texts, scores):
            value = normalized_text(str(text_value))
            if value:
                candidates.append({"text": value, "score": round(float(score), 5)})
    arabic = [
        item for item in candidates
        if any("\u0600" <= char <= "\u06ff" for char in item["text"])
    ]
    if not arabic:
        return "", None, candidates
    selected = max(arabic, key=lambda item: item["score"])
    return selected["text"], selected["score"], candidates


def make_ocr_patch(paths: dict[str, Path], row: dict[str, str]) -> Path:
    source = expected_output_folder(paths, row["pair_id"]) / "edited_region.png"
    with Image.open(source) as image:
        patch = image.convert("RGB")
    if patch.height < 160:
        scale = min(4, max(2, (160 + patch.height - 1) // patch.height))
        patch = patch.resize(
            (patch.width * scale, patch.height * scale), Image.Resampling.LANCZOS
        )
    folder = paths["root"] / "auto_evaluation" / "input_patches"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"{row['pair_id']}.png"
    atomic_save_png(patch, destination)
    return destination


def reference_similarity(output: Path, reference: Path) -> tuple[float, float]:
    """Return global SSIM and PSNR after matching the reference dimensions.

    This is a reproducible image-similarity proxy.  It is not a perceptual or
    native-reader score and is reported separately from OCR accuracy.
    """
    import numpy as np

    with Image.open(output) as image:
        generated = image.convert("RGB")
    with Image.open(reference) as image:
        target = image.convert("RGB")
    if generated.size != target.size:
        generated = generated.resize(target.size, Image.Resampling.LANCZOS)
    first = np.asarray(generated, dtype=np.float64) / 255.0
    second = np.asarray(target, dtype=np.float64) / 255.0
    difference = first - second
    mse = float(np.mean(difference * difference))
    psnr = 99.0 if mse <= 1e-15 else float(10.0 * math.log10(1.0 / mse))
    mu_first = float(np.mean(first))
    mu_second = float(np.mean(second))
    var_first = float(np.var(first))
    var_second = float(np.var(second))
    covariance = float(np.mean((first - mu_first) * (second - mu_second)))
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    denominator = (
        (mu_first * mu_first + mu_second * mu_second + c1)
        * (var_first + var_second + c2)
    )
    ssim = (
        ((2 * mu_first * mu_second + c1) * (2 * covariance + c2))
        / denominator
        if denominator
        else 1.0
    )
    return round(max(-1.0, min(1.0, ssim)), 6), round(psnr, 4)


def write_automatic_review(path: Path, rows: list[dict]) -> None:
    write_csv(path, AUTO_FIELDS, rows)


def apply_automatic_answers(
    paths: dict[str, Path], manifest_rows: list[dict[str, str]], auto_rows: list[dict]
) -> None:
    fields, review_rows = read_csv_rows(paths["review"])
    if fields != list(REVIEW_FIELDS):
        raise ValueError(f"Keep review.csv columns exactly as created: {REVIEW_FIELDS}")
    by_auto = {row["pair_id"]: row for row in auto_rows}
    by_review = {row["pair_id"]: row for row in review_rows}
    output: list[dict] = []
    for manifest in manifest_rows:
        pair_id = manifest["pair_id"]
        review = by_review[pair_id]
        automatic = by_auto.get(pair_id)
        if automatic is not None:
            note = review.get("notes", "").strip()
            auto_owned = not note or note.startswith("[AUTO OCR]")
            decision_fields = REVIEW_FIELDS[5:9]
            no_manual_decisions = not any(review.get(field, "").strip()
                                          for field in decision_fields)
            if auto_owned or no_manual_decisions:
                review["output_exact_yes_no"] = automatic["exact_match"]
                review["output_readable_yes_no"] = automatic["readable_proxy"]
                review["dots_correct_yes_no_uncertain"] = automatic["dots_proxy"]
                review["joins_correct_yes_no_uncertain"] = automatic["joins_proxy"]
                confidence = automatic["ocr_confidence"] or "none"
                review["notes"] = (
                    "[AUTO OCR] prediction=" + repr(automatic["ocr_prediction"])
                    + f"; confidence={confidence}; OCR/dot/join values are proxies, "
                    "not native-reader judgments."
                )
        output.append(review)
    write_csv(paths["review"], REVIEW_FIELDS, output)


def make_optional_spot_check(
    repo: Path, paths: dict[str, Path], auto_rows: list[dict]
) -> None:
    def confidence(row: dict) -> float:
        try:
            return float(row["ocr_confidence"])
        except (TypeError, ValueError):
            return -1.0

    ranked = sorted(
        auto_rows,
        key=lambda row: (
            row["exact_match"] == "yes",
            row["ocr_status"] != "no_arabic_detected",
            confidence(row),
            -float(row["character_error_rate"]),
            row["pair_id"],
        ),
    )[: min(20, len(auto_rows))]
    fields = (
        "pair_id", "target_text", "ocr_prediction", "ocr_confidence",
        "ocr_status", "character_error_rate", "reference_global_ssim",
        "output_path", "reference_path", "optional_human_ok_yes_no", "notes",
    )
    items = []
    for row in ranked:
        folder = expected_output_folder(paths, row["pair_id"])
        items.append({
            **{field: row.get(field, "") for field in fields},
            "output_path": relative(folder / "edited_region.png", repo),
            "reference_path": relative(
                paths["inputs"] / row["pair_id"] / "target_reference.png", repo
            ),
            "optional_human_ok_yes_no": "",
            "notes": "Optional only; this row does not block the Stage 8 report.",
        })
    write_csv(paths["spot_check"], fields, items)


def ocr_worker(repo: Path) -> None:
    os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "BOS")
    print("Loading Arabic PP-OCRv5 on CPU; MKLDNN=False; HPI=False", flush=True)
    from paddleocr import PaddleOCR
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for package in ("paddlepaddle", "paddleocr", "paddlex", "numpy", "Pillow"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "unknown"
    print("OCR runtime versions: " + json.dumps(versions, sort_keys=True), flush=True)

    _lock, _audit, manifest_rows = load_locked_stage7(repo)
    paths = stage_paths(repo)
    evaluator = {
        "schema": "stage8-ocr-cpu-compatible-v1",
        "device": "cpu", "enable_mkldnn": False, "enable_hpi": False,
        "cpu_threads": 4,
        "detector": "PP-OCRv5_mobile_det", "recognizer": OCR_MODEL,
        "versions": versions,
    }
    evaluator_file = paths["root"] / "evaluation_runtime.json"
    previous_evaluator = (json.loads(evaluator_file.read_text(encoding="utf-8"))
                          if evaluator_file.is_file() else None)
    generated = [
        row for row in manifest_rows
        if output_complete(expected_output_folder(paths, row["pair_id"]))
    ]
    existing: dict[str, dict] = {}
    if paths["automatic_review"].is_file():
        fields, old_rows = read_csv_rows(paths["automatic_review"])
        if fields != list(AUTO_FIELDS):
            raise ValueError(
                f"Keep automatic_review.csv columns exactly as created: {AUTO_FIELDS}"
            )
        existing = {row["pair_id"]: row for row in old_rows}

    if previous_evaluator != evaluator:
        if existing:
            backup = paths["root"] / "automatic_review.before_cpu_compat.csv"
            if not backup.exists():
                atomic_copy(paths["automatic_review"], backup)
            print("Evaluator backend changed: recomputing OCR for saved images.", flush=True)
        existing = {}
        write_automatic_review(paths["automatic_review"], [])
        write_json(evaluator_file, evaluator)

    hashes: dict[str, tuple[str, str]] = {}
    pending: list[dict[str, str]] = []
    for row in generated:
        output = expected_output_folder(paths, row["pair_id"]) / "edited_region.png"
        reference = paths["inputs"] / row["pair_id"] / "target_reference.png"
        current_hashes = (sha256_file(output), sha256_file(reference))
        hashes[row["pair_id"]] = current_hashes
        old = existing.get(row["pair_id"], {})
        if (
            old.get("crop_sha256") != current_hashes[0]
            or old.get("reference_sha256") != current_hashes[1]
            or old.get("ocr_model") != OCR_MODEL
            or old.get("target_text") != row["target_text"]
        ):
            pending.append(row)

    if pending:
        print(
            f"Starting automatic Arabic OCR for {len(pending)} of "
            f"{len(generated)} generated images.",
            flush=True,
        )
        ocr = PaddleOCR(
            lang="ar",
            ocr_version=OCR_VERSION,
            device="cpu",
            # Bypass the PIR -> oneDNN attribute conversion failure on CPU.
            enable_mkldnn=False,
            enable_hpi=False,
            cpu_threads=4,
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name=OCR_MODEL,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
    else:
        ocr = None

    for index, row in enumerate(pending, start=1):
        pair_id = row["pair_id"]
        patch = make_ocr_patch(paths, row)
        prediction, confidence, candidates = choose_ocr_text(ocr.predict(str(patch)))
        target = normalized_text(row["target_text"])
        exact = prediction == target
        if not prediction:
            ocr_status = "no_arabic_detected"
            readable = "no"
        elif exact or (confidence is not None and confidence >= OCR_MIN_READABLE_CONFIDENCE):
            ocr_status = "ok"
            readable = "yes"
        else:
            ocr_status = "low_confidence"
            readable = "no"
        # Correct OCR cannot establish correct visual joins or dots. Keep these
        # unknown even on exact recognition; dot-family matches are flags only.
        dots_proxy = "uncertain"
        joins_proxy = "uncertain"
        if not exact and prediction and dotless_proxy_text(prediction) == dotless_proxy_text(target):
            dots_proxy = "no"
        errors = edit_distance(target, prediction)
        ssim, psnr = reference_similarity(
            expected_output_folder(paths, pair_id) / "edited_region.png",
            paths["inputs"] / pair_id / "target_reference.png",
        )
        existing[pair_id] = {
            "pair_id": pair_id,
            "target_text": target,
            "seed": str(SEED),
            "crop_sha256": hashes[pair_id][0],
            "reference_sha256": hashes[pair_id][1],
            "ocr_model": OCR_MODEL,
            "ocr_prediction": prediction,
            "ocr_confidence": "" if confidence is None else confidence,
            "ocr_status": ocr_status,
            "exact_match": "yes" if exact else "no",
            "readable_proxy": readable,
            "dots_proxy": dots_proxy,
            "joins_proxy": joins_proxy,
            "character_errors": errors,
            "target_characters": len(target),
            "character_error_rate": round(errors / len(target), 6),
            "reference_global_ssim": ssim,
            "reference_psnr_db": psnr,
            "candidates_json": json.dumps(candidates, ensure_ascii=False),
        }
        ordered = [existing[item["pair_id"]] for item in generated
                   if item["pair_id"] in existing]
        write_automatic_review(paths["automatic_review"], ordered)
        apply_automatic_answers(paths, manifest_rows, ordered)
        print(
            f"AUTO {index}/{len(pending)} {pair_id}: {prediction!r} "
            f"(target {target!r})",
            flush=True,
        )

    ordered = [existing[item["pair_id"]] for item in generated
               if item["pair_id"] in existing]
    write_automatic_review(paths["automatic_review"], ordered)
    apply_automatic_answers(paths, manifest_rows, ordered)
    make_optional_spot_check(repo, paths, ordered)
    print(
        f"Automatic evaluation complete: {len(ordered)}/{len(generated)} "
        "generated images.",
        flush=True,
    )


def run_automatic_evaluation(repo: Path) -> None:
    paths = stage_paths(repo)
    _lock, _audit, rows = load_locked_stage7(repo)
    generated = sum(
        output_complete(expected_output_folder(paths, row["pair_id"])) for row in rows
    )
    if generated == 0:
        raise RuntimeError("No Stage 8 outputs exist. Run the GPU generation first.")

    shared_environment = repo / "stage4_evaluation" / "ocr_runtime"
    local_environment = paths["root"] / "ocr_runtime"
    if (
        (shared_environment / "bin/python").is_file()
        and (shared_environment / "ocr_packages_ready.json").is_file()
    ):
        environment = shared_environment
        print("Reusing the verified Stage 4 Arabic OCR environment.", flush=True)
    else:
        environment = local_environment
    python = environment / "bin/python"
    child_env = os.environ.copy()
    child_env.setdefault("PADDLE_PDX_MODEL_SOURCE", "BOS")
    child_env["PYTHONUNBUFFERED"] = "1"

    def status(message: str) -> None:
        atomic_text(paths["ocr_status"], message + "\n")
        print(message, flush=True)

    def run_logged(command: list[str], description: str) -> None:
        status(description)
        with paths["ocr_log"].open("a", encoding="utf-8") as log:
            log.write("\n" + description + "\n")
            log.flush()
            process = subprocess.Popen(
                command,
                cwd=repo,
                env=child_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            return_code = process.wait()
        if return_code:
            # Include the child's actual failure instead of only an exit code.
            tail = "\n".join(paths["ocr_log"].read_text(
                encoding="utf-8", errors="replace").splitlines()[-45:])
            raise RuntimeError(
                f"{description} failed with exit code {return_code}. "
                f"Read {paths['ocr_log']} for details.\n"
                f"Last OCR log lines:\n{tail}"
            )

    with paths["ocr_log"].open("a", encoding="utf-8") as log:
        log.write("\n=== Stage 8 automatic evaluation: " + utc_now() + " ===\n")
    try:
        if not python.is_file():
            status("Creating the isolated CPU Arabic OCR environment (one time only)...")
            venv.EnvBuilder(with_pip=True).create(environment)
        ready = environment / "ocr_packages_ready.json"
        if not ready.is_file():
            run_logged(
                [
                    str(python), "-m", "pip", "install", "--prefer-binary",
                    "paddlepaddle>=3,<4", "paddleocr==3.6.0", "Pillow",
                ],
                "Installing automatic Arabic OCR dependencies",
            )
        run_logged(
            [
                str(python), "-c",
                "import paddle, paddleocr, PIL, numpy; "
                "print('Arabic OCR environment verified')",
            ],
            "Verifying automatic Arabic OCR environment",
        )
        if not ready.is_file():
            write_json(ready, {"ocr_model": OCR_MODEL, "paddleocr": "3.6.0"})
        run_logged(
            [str(python), "-u", str(repo / "stage8_textflux.py"), "--ocr-worker"],
            "Running automatic Arabic OCR and image-similarity evaluation",
        )
        if paths["ocr_error"].exists():
            paths["ocr_error"].unlink()
        status(
            "Automatic evaluation complete. Results: "
            + str(paths["automatic_review"])
        )
    except Exception:
        atomic_text(
            paths["ocr_error"],
            traceback.format_exc() + "\nFull log: " + str(paths["ocr_log"]) + "\n",
        )
        status(
            "Automatic evaluation failed. Read " + str(paths["ocr_error"])
            + " and " + str(paths["ocr_log"])
        )
        raise


def normalize_choice(value: str) -> str:
    return value.strip().lower()


def make_output_mask_previews(paths: dict[str, Path], rows: list[dict]) -> None:
    """Create optional red overlays without changing inference/scoring images.

    Uses the prepared source mask, the saved glyph-strip height, and the exact
    result dimensions. It never uses OCR boxes or the paired target reference.
    Called by report, so it also backfills previews for previously finished runs.
    """
    names = ("result_mask_overlay.png", "generated_context_mask_overlay.png")
    opacity = 0.45
    created = reused = 0
    for row in rows:
        folder = expected_output_folder(paths, row["pair_id"])
        if not output_complete(folder):
            continue
        inputs = paths["inputs"] / row["pair_id"]
        input_json = inputs / "input.json"
        metadata = json.loads(input_json.read_text(encoding="utf-8"))
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        fingerprint = {
            "schema": "stage8-red-mask-preview-v1",
            "opacity": opacity,
            "input_metadata_sha256": sha256_file(input_json),
            "input_mask_sha256": sha256_file(inputs / "mask.png"),
            "result_sha256": sha256_file(folder / "result.png"),
            "rendered_sha256": sha256_file(folder / "rendered.png"),
        }
        # Never silently place a mask from a different preparation over a result.
        expected = (
            (fingerprint["input_metadata_sha256"], run.get("input_metadata_sha256")),
            (fingerprint["input_mask_sha256"], metadata.get("prepared_sha256", {}).get("mask.png")),
            (fingerprint["result_sha256"], run.get("output_sha256", {}).get("result.png")),
            (fingerprint["rendered_sha256"], run.get("output_sha256", {}).get("rendered.png")),
        )
        if any(actual != recorded for actual, recorded in expected):
            raise RuntimeError(
                f"Cannot create an aligned mask preview for {row['pair_id']}: "
                "a saved input/result differs from its generation record. "
                "Keep the original files and investigate the mismatch."
            )
        receipt = folder / "mask_preview.json"
        cached = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else {}
        if cached.get("fingerprint") == fingerprint and all(
            (folder / name).is_file()
            and sha256_file(folder / name) == cached.get("output_sha256", {}).get(name)
            for name in names
        ):
            reused += 1
            continue

        with Image.open(inputs / "mask.png") as image:
            source_mask = image.convert("L")
        with Image.open(folder / "rendered.png") as image:
            glyph_width, glyph_height = image.size
        with Image.open(folder / "result.png") as image:
            result = image.convert("RGB")
        input_size = tuple(metadata["input_size"])
        if source_mask.size != input_size or glyph_width != input_size[0]:
            raise RuntimeError(f"Unexpected saved mask/glyph dimensions for {row['pair_id']}.")
        if source_mask.getbbox() is None:
            raise RuntimeError(f"The saved edit mask is empty for {row['pair_id']}.")

        # The reference strip occupies the top of result.png. Keep it unpainted.
        combined_mask = Image.new("L", (input_size[0], input_size[1] + glyph_height), 0)
        combined_mask.paste(source_mask, (0, glyph_height))
        if combined_mask.size != result.size:
            combined_mask = combined_mask.resize(result.size, Image.Resampling.NEAREST)
        tinted = Image.blend(result, Image.new("RGB", result.size, "red"), opacity)
        full_preview = Image.composite(tinted, result, combined_mask)
        context_bbox = mapped_result_bbox(
            metadata["context_content_bbox"], input_size, glyph_height, result.size,
        )
        save_pil_atomically(full_preview, folder / names[0])
        save_pil_atomically(full_preview.crop(context_bbox), folder / names[1])
        write_json(receipt, {
            "fingerprint": fingerprint,
            "purpose": "Visualization only: the red area is the intended edit region, not an accuracy judgment.",
            "output_sha256": {name: sha256_file(folder / name) for name in names},
        })
        created += 1
    print(f"Red-mask previews: created {created}; reused {reused}. Visualization only.", flush=True)


def make_report(
    repo: Path, paths: dict[str, Path], lock: dict, rows: list[dict[str, str]]
) -> None:
    statuses = refresh_run_manifest(repo, paths, rows)
    make_output_mask_previews(paths, rows)
    make_contact_sheets(repo, paths, rows)
    generated = sum(row["status"] == "complete" for row in statuses)
    failed = sum(row["status"] == "failed" for row in statuses)
    automatic: list[dict[str, str]] = []
    if paths["automatic_review"].is_file():
        fields, automatic = read_csv_rows(paths["automatic_review"])
        if fields != list(AUTO_FIELDS):
            raise ValueError(
                f"Keep automatic_review.csv columns exactly as created: {AUTO_FIELDS}"
            )
        valid_ids = {row["pair_id"] for row in rows}
        actual_ids = [row["pair_id"] for row in automatic]
        if len(actual_ids) != len(set(actual_ids)) or not set(actual_ids).issubset(valid_ids):
            raise ValueError("automatic_review.csv contains duplicate or unknown pair IDs.")

    exact_count = sum(row["exact_match"] == "yes" for row in automatic)
    readable_count = sum(row["readable_proxy"] == "yes" for row in automatic)
    no_detection = sum(
        row["ocr_status"] == "no_arabic_detected" for row in automatic
    )
    dot_only_proxy = sum(row["dots_proxy"] == "no" for row in automatic)
    dot_uncertain = sum(row["dots_proxy"] == "uncertain" for row in automatic)
    join_uncertain = sum(row["joins_proxy"] == "uncertain" for row in automatic)
    total_errors = sum(int(row["character_errors"]) for row in automatic)
    total_characters = sum(int(row["target_characters"]) for row in automatic)
    confidences = [
        float(row["ocr_confidence"])
        for row in automatic if row["ocr_confidence"].strip()
    ]
    ssim_values = [float(row["reference_global_ssim"]) for row in automatic]
    psnr_values = [float(row["reference_psnr_db"]) for row in automatic]
    metrics = {
        "schema": "textflux-arabic-stage8-metrics-v3-context-auto-ocr",
        "evaluation_label": "Automatic Arabic OCR and reference-image proxies",
        "ocr_model": OCR_MODEL,
        "dataset_fingerprint_sha256": lock.get("fingerprint_sha256"),
        "locked_pairs": len(rows),
        "generated": generated,
        "failed": failed,
        "automatically_evaluated": len(automatic),
        "exact_matches": exact_count,
        "exact_match_fraction": (
            round(exact_count / len(automatic), 6) if automatic else None
        ),
        "readable_proxy": readable_count,
        "readable_proxy_fraction": (
            round(readable_count / len(automatic), 6) if automatic else None
        ),
        "character_error_rate_including_no_detection": (
            round(total_errors / total_characters, 6) if total_characters else None
        ),
        "no_arabic_detection": no_detection,
        "possible_dot_only_errors": dot_only_proxy,
        "dots_uncertain": dot_uncertain,
        "joins_uncertain": join_uncertain,
        "mean_ocr_confidence_detected_only": (
            round(sum(confidences) / len(confidences), 6) if confidences else None
        ),
        "mean_reference_global_ssim": (
            round(sum(ssim_values) / len(ssim_values), 6) if ssim_values else None
        ),
        "mean_reference_psnr_db": (
            round(sum(psnr_values) / len(psnr_values), 4) if psnr_values else None
        ),
        "manual_review_required": False,
        "limitations": (
            "Recognition errors can come from the OCR or from the generated text. "
            "Generation execution failures are reported separately. Dot-family "
            "confusions are heuristic flags, not visual annotations. Visual dots, "
            "joins and subjective quality are not validated by OCR, even if exact. "
            "Reference SSIM/PSNR compare resized, possibly unaligned crops and "
            "must not be interpreted as spelling accuracy or benchmark image fidelity."
        ),
        "settings": {
            "seed": SEED,
            "steps": STEPS,
            "guidance_scale": GUIDANCE_SCALE,
            "mask_protocol": MASK_PROTOCOL,
            "preprocessing": preprocessing_settings(),
            "vae_tiling": VAE_TILING,
        },
    }
    write_json(paths["metrics"], metrics)

    lines = [
        "Stage 8 TextFlux Arabic baseline: pretrained weights, context protocol v3",
        f"Locked Stage 7 core test pairs: {len(rows)}",
        f"Settings: seed={SEED}; steps={STEPS}; guidance={GUIDANCE_SCALE}",
        f"Mask protocol: {MASK_PROTOCOL}",
        "Model canvas: 1024x1024, aspect-preserving context resize + edge padding.",
        "This is a local evaluation protocol, not a reproduction of a paper's score.",
        "The paired target reference was not used as model input.",
        "",
        f"Generated: {generated}/{len(rows)}; failed: {failed}",
        f"Automatically evaluated: {len(automatic)}/{generated}",
        f"Automatic evaluator: {OCR_MODEL}",
    ]
    if automatic:
        lines.extend((
            f"OCR exact matches: {exact_count}/{len(automatic)}",
            f"OCR-readable proxy: {readable_count}/{len(automatic)}",
            "Character error rate (no detection included): "
            + str(metrics["character_error_rate_including_no_detection"]),
            f"No Arabic OCR detection: {no_detection}",
            f"Possible dot-only errors: {dot_only_proxy}",
            "Mean reference global SSIM: "
            + str(metrics["mean_reference_global_ssim"]),
            "Mean reference PSNR (dB): "
            + str(metrics["mean_reference_psnr_db"]),
        ))
    lines.append("")
    if failed:
        lines.append(
            "HOLD: generation failures exist. Inspect error.json before increasing "
            "the limit. Completed images are retained."
        )
    elif len(automatic) < generated:
        lines.append(
            "OCR INCOMPLETE: saved images exist, but automatic evaluation is not "
            "finished. Inspect automatic_evaluation.log and retry auto-evaluate "
            "before expanding the run."
        )
    elif generated < len(rows):
        lines.append(
            "PARTIAL RUN: fewer than all core pairs were requested/completed. For a "
            "three-image smoke test this is expected. Inspect masks and generated "
            "contexts before submitting the 200-pair run."
        )
    else:
        lines.append(
            "COMPLETE: the pretrained TextFlux Arabic context baseline is generated and automatically "
            "evaluated. No manual CSV completion is required. The optional_spot_check.csv "
            "file contains only a small non-blocking quality-control sample."
        )
    lines.append(
        "Automatic scores are OCR measurements, not native-reader judgments. "
        "Visual dot/join correctness remains unvalidated even for exact OCR. "
        "SSIM/PSNR use potentially unaligned reference crops (descriptive only). "
        "Stage 8 measures a baseline and does not claim an Arabic model improvement."
    )
    atomic_text(paths["summary"], "\n".join(lines) + "\n")
    print("\n".join(lines))
    print("Saved:", paths["summary"])
    print("Metrics:", paths["metrics"])


def print_status(repo: Path) -> None:
    paths = stage_paths(repo)
    print("Stage 8 TextFlux Arabic baseline status")
    print("Stage 8 folder:", paths["root"])
    stage7_ready = all(
        (repo / STAGE7_PREPARED / name).is_file()
        for name in (
            "dataset_lock.json",
            "audit_summary.json",
            "stage7_summary.txt",
            STAGE7_MANIFEST,
        )
    )
    print("Stage 7 lock and manifest:", "yes" if stage7_ready else "no")
    if not paths["experiment"].is_file():
        print("Prepared inputs: no")
        print("Next command: python stage8_textflux.py prepare")
        return
    print("Prepared inputs: yes")
    if paths["run_manifest"].is_file():
        _fields, statuses = read_csv_rows(paths["run_manifest"])
        counts = {
            value: sum(row.get("status") == value for row in statuses)
            for value in ("complete", "failed", "partial", "pending")
        }
        print(
            "Generation: "
            + "; ".join(f"{key}={value}" for key, value in counts.items())
        )
        if counts["failed"]:
            print("Next: inspect output error.json files, then resubmit the SLURM job.")
        elif counts["pending"] or counts["partial"]:
            print(
                "Next smoke test: sbatch sbatch_my_script8.slurm\n"
                "Then full core set: sbatch --export=ALL,STAGE8_LIMIT=200 "
                "sbatch_my_script8.slurm"
            )
        else:
            automatic_count = 0
            if paths["automatic_review"].is_file():
                _auto_fields, auto_rows = read_csv_rows(paths["automatic_review"])
                automatic_count = len(auto_rows)
            if automatic_count < counts["complete"]:
                print("Next command: python stage8_textflux.py auto-evaluate")
            else:
                print("Next command: python stage8_textflux.py report")
    else:
        print("Generation: not started")
        print("Next command: sbatch sbatch_my_script8.slurm")


def main() -> None:
    repo = Path(__file__).resolve().parent
    os.chdir(repo)
    if sys.argv[1:] == ["--ocr-worker"]:
        ocr_worker(repo)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        nargs="?",
        default="status",
        choices=("status", "prepare", "run", "auto-evaluate", "report"),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N locked pairs. Omit to run all pairs.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately after the first failed generation.",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    if args.action == "status":
        print_status(repo)
        return
    # Prevent two jobs (or prepare + run) from modifying the same experiment.
    root = stage_paths(repo)["root"]
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".stage8.lock").open("a") as process_lock:
        try:
            fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another Stage 8 command is using this output directory.") from exc
        execute_action(repo, args)


def execute_action(repo: Path, args) -> None:
    paths, lock, rows = prepare(repo)
    if args.limit is not None and args.limit > len(rows):
        print(
            f"Requested --limit {args.limit}; the locked manifest has only "
            f"{len(rows)} rows. All rows will be selected.",
            flush=True,
        )
        args.limit = len(rows)
    if args.action == "prepare":
        print("Next: submit sbatch_my_script8.slurm for a three-image GPU smoke test.")
    elif args.action == "run":
        run_gpu(repo, paths, rows, args.limit, args.fail_fast)
    elif args.action == "auto-evaluate":
        run_automatic_evaluation(repo)
    else:
        make_report(repo, paths, lock, rows)


if __name__ == "__main__":
    main()