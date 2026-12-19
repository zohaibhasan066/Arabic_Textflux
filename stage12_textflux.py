"""Stage 12: automatic EvArEST full-scene Arabic TextFlux test.

This optional, final experiment downloads the official EvArEST scene-text
detection test parquet, deterministically selects 20 full images with usable
Arabic word polygons, assigns 20 Arabic targets not found in the current
Stage 7 CSV vocabulary, and evaluates the unchanged TextFlux baseline against
the Stage 9 Arabic LoRA. It does not modify Stage 7--11 and must not be merged
with the locked 200-pair STIPLAR test.

Workflow (from the TextFlux repository root):

    python stage12_textflux.py prepare
    sbatch sbatch_my_script12.slurm
    # The SLURM script runs inference and creates the review bundle.
    # Open review/review.html, finish all fields, download review.csv,
    # and replace stage12_evar_est_external_test/review/review.csv with it.
    python stage12_textflux.py report

Generation uses the same seed, steps, guidance, mask expansion, bounded
context, aspect-preserving 1024-square letterbox, and VAE tiling as Stage 8/9.
The paired target image is not used.  Full-resolution review outputs are
reconstructed by inserting only the generated masked region into the original
full scene.  Model identity is hidden as A/B until the report is produced.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import html
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
import types
import unicodedata
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont, features


VERSION = "textflux-stage12-evar-est-full-scene-v2"
STAGE_DIR = Path("stage12_evar_est_external_test")
BASE_MODEL_ID = "black-forest-labs/FLUX.1-Fill-dev"
BASELINE_ENGINE = Path("run_inference_lora.py")
BASELINE_CHECKPOINT = Path(
    "weights/textflux-lora-beta/pytorch_lora_weights.safetensors"
)
ADAPTED_CHECKPOINT = Path(
    "stage9_arabic_lora/training/pytorch_lora_weights.safetensors"
)
FONT_FILE = Path("resource/font/Arial-Unicode-Regular.ttf")
CONDA_ENV_NAME = "arabic_textflux"

EXPECTED_CASES = 20
SEED = 42
STEPS = 50
GUIDANCE_SCALE = 30.0
CANVAS_SIZE = 1024
MAX_COMBINED_PIXELS = 1024 * 1280
MASK_PADDING_FRACTION = 0.10
MASK_MIN_PADDING_PIXELS = 4
CONTEXT_WIDTH_FACTOR = 3.0
CONTEXT_HEIGHT_FACTOR = 6.0
CONTEXT_MIN_SIDE = 256
VAE_TILING = True

DATASET_ID = "Melaraby/EvArEST-dataset-for-Arabic-scene-text-detection"
DATASET_FILE = "test_detection.parquet"
DATASET_REVISION = "b8da9988d260469a0017e95c92457d30bb51b9d1"
DATASET_SHA256 = "6040b2a2908748edb0e508fc8e0018702dd47db610bbdd2801b2e3bc74ddb692"
DATASET_LICENSE = "BSD-3-Clause"
DATASET_URL = (
    "https://huggingface.co/datasets/"
    f"{DATASET_ID}/resolve/{DATASET_REVISION}/{DATASET_FILE}"
)
SELECTION_SEED = "textflux-stage12-evar-est-v2"

# A deliberately broad list makes it possible to select 20 unique targets that
# do not occur in the current Stage 7 CSV vocabulary. Selection is deterministic
# and favors a character length similar to the source word.
TARGET_WORD_POOL = (
    "الاستدامة", "الروبوتات", "الخوارزميات", "الحوسبة", "البيانات",
    "الابتكار", "البرمجيات", "المختبر", "الأقمار", "الفضاء",
    "الذكاء", "الرقمنة", "الاستشعار", "المحاكاة", "الافتراضية",
    "السحابة", "التشفير", "الشبكات", "النمذجة", "الاستدلال",
    "الاستكشاف", "الطاقة", "البيئة", "الهندسة", "التطوير",
    "التقنية", "المعرفة", "البحوث", "التعليم", "الإبداع",
    "الجودة", "المستقبل", "المنصة", "المشاريع", "الخدمات",
    "الاتصالات", "الإلكترونيات", "الميكانيكا", "الفيزياء", "الكيمياء",
    "الرياضيات", "العمارة", "التصميم", "المكتبة", "الجامعة",
    "العيادة", "الصيدلية", "المستشفى", "المطار", "المحطة",
    "الحديقة", "المعرض", "المقهى", "المدينة", "الطريق",
    "السلام", "الطبيعة", "الباحثون", "المعلومات", "التحليلات",
    "الأتمتة", "الطائرات", "المركبات", "البطاريات", "البرمجة",
    "التجارب", "الاختبارات", "النتائج", "الأنظمة", "الحلول",
    "المجتمع", "الاقتصاد", "الثقافة", "المتاحف", "المسرح",
    "السينما", "الموسيقى", "الرياضة", "السياحة", "الفنادق",
    "المطاعم", "المتاجر", "المنتجات", "الصناعة", "الزراعة",
    "المياه", "المناخ", "الجيولوجيا", "الإحصاء", "المنطق",
    "الترجمة", "اللسانيات", "الاستجابة", "المرونة", "الكفاءة",
)

CASE_FIELDS = (
    "case_id", "image_path", "source_text", "target_text",
    "x1", "y1", "x2", "y2", "source_polygon_json",
    "dataset_id", "dataset_split", "dataset_image_name",
    "image_source", "license", "notes",
)
PREPARED_FIELDS = CASE_FIELDS + (
    "image_sha256", "image_width", "image_height", "target_seen_in_stage7",
)
REVIEW_FIELDS = (
    "review_id", "target_text",
    "a_exact", "b_exact", "a_readable", "b_readable",
    "a_dots", "b_dots", "a_joins", "b_joins",
    "preference", "notes",
)
REQUIRED_MODEL_OUTPUTS = (
    "result.png", "crop.png", "mask.png", "ori.png", "rendered.png",
    "edited_region.png", "generated_context.png", "full_scene.png",
    "words.txt", "run.json",
)
ANSWER_VALUES = {"yes", "no", "uncertain"}
PREFERENCE_VALUES = {"a", "b", "tie", "uncertain"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(text, encoding="utf-8")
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


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def save_png(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".partial.png")
    image.save(temporary, format="PNG")
    os.replace(temporary, path)


def save_jpeg(image: Image.Image, path: Path, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".partial.jpg")
    image.convert("RGB").save(
        temporary, format="JPEG", quality=quality, subsampling=0, optimize=True
    )
    os.replace(temporary, path)


def relative(path: Path, repo: Path) -> str:
    try:
        return path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def resolve_path(repo: Path, value: str) -> Path:
    path = Path(value.strip()).expanduser()
    return path if path.is_absolute() else repo / path


def paths(repo: Path) -> dict[str, Path]:
    root = repo / STAGE_DIR
    return {
        "root": root,
        "raw": root / "raw_images",
        "dataset": root / "dataset" / DATASET_FILE,
        "dataset_runtime": root / "dataset_runtime",
        "dataset_provenance": root / "dataset_provenance.json",
        "cases": root / "cases.csv",
        "prepared": root / "prepared_cases.csv",
        "inputs": root / "inputs",
        "outputs": root / "outputs",
        "runtime": root / "runtime",
        "adapted_engine": root / "runtime" / "run_inference_stage12_adapted.py",
        "protocol": root / "protocol.json",
        "run_manifest": root / "run_manifest.csv",
        "contacts": root / "contact_sheets",
        "review": root / "review",
        "review_csv": root / "review" / "review.csv",
        "review_html": root / "review" / "review.html",
        "review_assets": root / "review" / "assets",
        "answer_key": root / "private_answer_key.json",
        "bundle": root / "stage12_review_bundle.zip",
        "summary": root / "stage12_summary.txt",
        "metrics": root / "stage12_metrics.json",
    }


def preprocessing_settings() -> dict:
    return {
        "protocol": "source_context_letterbox_1024_v3",
        "canvas_size": CANVAS_SIZE,
        "context_width_factor": CONTEXT_WIDTH_FACTOR,
        "context_height_factor": CONTEXT_HEIGHT_FACTOR,
        "minimum_context_side": CONTEXT_MIN_SIDE,
        "mask_padding_fraction": MASK_PADDING_FRACTION,
        "mask_min_padding_pixels": MASK_MIN_PADDING_PIXELS,
        "resize": "aspect_preserving_lanczos_then_edge_letterbox",
        "reconstruction": "paste_generated_context_through_full_scene_polygon_mask",
    }


def install_local_pyarrow(p: dict[str, Path]) -> None:
    """Install only the parquet reader inside Stage 12 if it is unavailable."""
    try:
        import pyarrow.parquet  # noqa: F401
        return
    except ImportError:
        pass
    target = p["dataset_runtime"]
    target.mkdir(parents=True, exist_ok=True)
    marker = target / ".pyarrow_ready"
    if not marker.is_file():
        print("pyarrow is missing; installing an isolated Stage 12 copy...", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                "--no-input", "--no-deps", "--target", str(target), "pyarrow>=18,<24",
            ],
            check=True,
        )
        atomic_text(marker, utc_now() + "\n")
    sys.path.insert(0, str(target))
    try:
        import pyarrow.parquet  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("The isolated pyarrow installation failed.") from exc


def download_dataset(p: dict[str, Path]) -> Path:
    """Download the pinned EvArEST test parquet and verify its published hash."""
    destination = p["dataset"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and sha256_file(destination) == DATASET_SHA256:
        print("Using verified EvArEST test parquet:", destination)
        return destination
    if destination.exists():
        destination.unlink()
    partial = destination.with_name(destination.name + ".partial")
    print("Downloading EvArEST test split (approximately 301 MB)...", flush=True)
    # curl provides retries, redirect support, progress and resume without adding
    # another Python dependency. The final SHA-256 prevents silent corruption.
    command = [
        "curl", "--location", "--fail", "--retry", "5", "--retry-delay", "3",
        "--continue-at", "-", "--output", str(partial), DATASET_URL,
    ]
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError("curl is required to download the pinned EvArEST parquet.") from exc
    received_hash = sha256_file(partial)
    if received_hash != DATASET_SHA256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            "Downloaded EvArEST file failed SHA-256 verification.\n"
            f"Expected {DATASET_SHA256}; received {received_hash}. "
            "The partial file was removed; rerun prepare."
        )
    os.replace(partial, destination)
    return destination


def stage7_image_hashes(repo: Path) -> set[str]:
    hashes: set[str] = set()
    root = repo / "stage7_arabic_dataset" / "prepared"
    if not root.is_dir():
        return hashes
    hash_fields = {
        "source_sha256", "target_sha256", "full_scene_sha256", "image_sha256"
    }
    for csv_path in root.rglob("*.csv"):
        try:
            fields, rows = read_csv(csv_path)
        except Exception:
            continue
        active = hash_fields.intersection(fields)
        for row in rows:
            for key in active:
                value = row.get(key, "").strip().lower()
                if re.fullmatch(r"[0-9a-f]{64}", value):
                    hashes.add(value)
    return hashes


def arabic_letter_count(value: str) -> int:
    return sum(
        1 for character in value
        if "\u0621" <= character <= "\u064a" or "\u0671" <= character <= "\u06d3"
    )


def valid_arabic_instance(instance: dict, width: int, height: int) -> dict | None:
    if str(instance.get("language", "")).strip().casefold() != "arabic":
        return None
    text = unicodedata.normalize("NFC", str(instance.get("text", "")).strip())
    if text in {"", "###"} or arabic_letter_count(text) < 2:
        return None
    coordinates = instance.get("coordinates")
    if not isinstance(coordinates, list) or len(coordinates) != 8:
        return None
    try:
        values = [float(value) for value in coordinates]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in values):
        return None
    polygon = [[values[index], values[index + 1]] for index in range(0, 8, 2)]
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
    box_width, box_height = right - left, bottom - top
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        return None
    if box_width < 45 or box_height < 16 or box_width * box_height < 1000:
        return None
    aspect = box_width / box_height
    if not (0.8 <= aspect <= 18.0):
        return None
    if box_width > width * 0.85 or box_height > height * 0.50:
        return None
    return {
        "text": text,
        "polygon": polygon,
        "bbox": [left, top, right, bottom],
        "area": box_width * box_height,
    }


def choose_targets(repo: Path, source_texts: list[str]) -> list[str]:
    seen = stage7_vocabulary(repo)
    available = [
        unicodedata.normalize("NFC", word)
        for word in TARGET_WORD_POOL
        if unicodedata.normalize("NFC", word) not in seen
    ]
    available = list(dict.fromkeys(available))
    if len(available) < EXPECTED_CASES:
        raise RuntimeError(
            f"Only {len(available)} candidate targets are unseen in Stage 7; "
            f"{EXPECTED_CASES} are required."
        )
    selected: list[str] = []
    for source in source_texts:
        source_length = arabic_letter_count(source)
        candidates = [word for word in available if word != source]
        target = min(
            candidates,
            key=lambda word: (
                abs(arabic_letter_count(word) - source_length),
                arabic_letter_count(word), word,
            ),
        )
        selected.append(target)
        available.remove(target)
    return selected


def create_automatic_cases(repo: Path) -> None:
    """Create exactly 20 reproducible cases from EvArEST's official test split."""
    p = paths(repo)
    p["root"].mkdir(parents=True, exist_ok=True)
    p["raw"].mkdir(parents=True, exist_ok=True)
    parquet_path = download_dataset(p)
    install_local_pyarrow(p)
    import pyarrow.parquet as pq

    stage7_hashes = stage7_image_hashes(repo)
    parquet = pq.ParquetFile(parquet_path)
    candidates: list[dict] = []
    for batch in parquet.iter_batches(
        batch_size=1,
        columns=("image_name", "image_bytes", "image_width", "image_height", "instances"),
    ):
        record = batch.to_pylist()[0]
        try:
            image_bytes = bytes(record["image_bytes"])
            with Image.open(io.BytesIO(image_bytes)) as opened:
                image = opened.convert("RGB")
            width, height = image.size
            instances = json.loads(record["instances"])
        except Exception:
            continue
        if width < 320 or height < 200 or not isinstance(instances, list):
            continue
        image_hash = hashlib.sha256(image_bytes).hexdigest()
        if image_hash in stage7_hashes:
            continue
        valid = [
            parsed for instance in instances
            if (parsed := valid_arabic_instance(instance, width, height)) is not None
        ]
        if not valid:
            continue
        # Prefer a large, legible Arabic region, without using target pixels or
        # any result from either model.
        region = max(valid, key=lambda item: item["area"])
        candidates.append({
            "image_name": str(record["image_name"]),
            "image": image,
            "image_hash": image_hash,
            "width": width,
            "height": height,
            "region": region,
        })
    if len(candidates) < EXPECTED_CASES:
        raise RuntimeError(
            f"EvArEST test split produced only {len(candidates)} eligible Arabic full scenes; "
            f"{EXPECTED_CASES} are required."
        )
    candidates.sort(key=lambda item: item["image_name"])
    random.Random(SELECTION_SEED).shuffle(candidates)
    chosen = candidates[:EXPECTED_CASES]
    targets = choose_targets(repo, [item["region"]["text"] for item in chosen])
    rows = []
    selected_hashes = set()
    for index, (item, target) in enumerate(zip(chosen, targets), start=1):
        case_id = f"evar_est_{index:02d}"
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", item["image_name"]).strip("_")
        image_path = p["raw"] / f"{case_id}_{safe_name[:48]}.png"
        save_png(item["image"], image_path)
        left, top, right, bottom = item["region"]["bbox"]
        rows.append({
            "case_id": case_id,
            "image_path": relative(image_path, repo),
            "source_text": item["region"]["text"],
            "target_text": target,
            "x1": f"{left:g}", "y1": f"{top:g}",
            "x2": f"{right:g}", "y2": f"{bottom:g}",
            "source_polygon_json": json.dumps(item["region"]["polygon"], separators=(",", ":")),
            "dataset_id": DATASET_ID,
            "dataset_split": "test",
            "dataset_image_name": item["image_name"],
            "image_source": f"https://huggingface.co/datasets/{DATASET_ID}",
            "license": DATASET_LICENSE,
            "notes": "Automatically selected Arabic polygon; target unseen in current Stage 7 CSV vocabulary",
        })
        selected_hashes.add(sha256_file(image_path))
    if selected_hashes.intersection(stage7_hashes):
        raise RuntimeError("An exact selected image hash overlaps the current Stage 7 hash inventory.")
    write_csv(p["cases"], CASE_FIELDS, rows)
    write_json(p["dataset_provenance"], {
        "version": VERSION,
        "dataset_id": DATASET_ID,
        "dataset_file": DATASET_FILE,
        "dataset_revision": DATASET_REVISION,
        "dataset_sha256": DATASET_SHA256,
        "dataset_license": DATASET_LICENSE,
        "dataset_split": "test",
        "dataset_rows": parquet.metadata.num_rows,
        "eligible_images": len(candidates),
        "selected_images": EXPECTED_CASES,
        "selection_seed": SELECTION_SEED,
        "selection_rule": "deterministic shuffled eligible images; largest valid Arabic polygon per image",
        "stage7_exact_hash_overlap": 0,
        "target_rule": "unique target absent from current Stage 7 CSV target vocabulary; closest Arabic-letter count",
        "created_utc": utc_now(),
    })
    print(f"Automatically selected {len(rows)} EvArEST test images and regions.")


def init_stage(repo: Path) -> None:
    create_automatic_cases(repo)
    print("Automatic external cases:", paths(repo)["cases"])
    print("Next: python stage12_textflux.py prepare")


def verify_image(path: Path) -> tuple[int, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Image does not exist: {path}")
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
    except Exception as exc:
        raise RuntimeError(f"Cannot read image {path}: {exc}") from exc
    if width < 64 or height < 64:
        raise ValueError(f"Image is too small ({width}x{height}): {path}")
    return width, height


def parse_coordinate(row: dict[str, str], key: str, line: int) -> float:
    try:
        value = float(row.get(key, "").strip())
    except ValueError as exc:
        raise ValueError(f"cases.csv row {line}: {key} must be a number") from exc
    if not math.isfinite(value):
        raise ValueError(f"cases.csv row {line}: {key} must be finite")
    return value


def stage7_vocabulary(repo: Path) -> set[str]:
    vocabulary: set[str] = set()
    root = repo / "stage7_arabic_dataset" / "prepared"
    if not root.is_dir():
        return vocabulary
    for csv_path in root.rglob("*.csv"):
        try:
            fields, rows = read_csv(csv_path)
        except Exception:
            continue
        if "target_text" not in fields:
            continue
        for row in rows:
            value = unicodedata.normalize("NFC", row.get("target_text", "").strip())
            if value:
                vocabulary.add(value)
    return vocabulary


def load_cases(repo: Path, require_twenty: bool = True) -> list[dict]:
    p = paths(repo)
    if not p["cases"].is_file():
        create_automatic_cases(repo)
    fields, raw_rows = read_csv(p["cases"])
    missing = sorted(set(CASE_FIELDS).difference(fields))
    if missing:
        raise ValueError("cases.csv is missing columns: " + ", ".join(missing))
    if require_twenty and len(raw_rows) != EXPECTED_CASES:
        raise ValueError(
            f"Stage 12 requires exactly {EXPECTED_CASES} cases; cases.csv has "
            f"{len(raw_rows)}. Keep this small final experiment fixed at 20."
        )
    if not raw_rows:
        raise ValueError("cases.csv has no data rows.")

    seen_ids: set[str] = set()
    vocabulary = stage7_vocabulary(repo)
    rows: list[dict] = []
    for line, raw in enumerate(raw_rows, start=2):
        case_id = raw.get("case_id", "").strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", case_id):
            raise ValueError(
                f"cases.csv row {line}: invalid case_id {case_id!r}; use letters, "
                "numbers, underscore or hyphen"
            )
        if case_id in seen_ids:
            raise ValueError(f"cases.csv row {line}: duplicate case_id {case_id!r}")
        seen_ids.add(case_id)
        target = unicodedata.normalize("NFC", raw.get("target_text", "").strip())
        if not target or "\n" in target or "\r" in target:
            raise ValueError(f"cases.csv row {line}: target_text must be one nonempty line")
        image_path = resolve_path(repo, raw.get("image_path", ""))
        width, height = verify_image(image_path)
        x1 = parse_coordinate(raw, "x1", line)
        y1 = parse_coordinate(raw, "y1", line)
        x2 = parse_coordinate(raw, "x2", line)
        y2 = parse_coordinate(raw, "y2", line)
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(
                f"cases.csv row {line}: bbox {(x1, y1, x2, y2)} is outside "
                f"image size {(width, height)}"
            )
        if x2 - x1 < 4 or y2 - y1 < 4:
            raise ValueError(f"cases.csv row {line}: selected word box is too small")
        try:
            polygon = json.loads(raw.get("source_polygon_json", ""))
            polygon = [[float(point[0]), float(point[1])] for point in polygon]
        except (ValueError, TypeError, json.JSONDecodeError, IndexError) as exc:
            raise ValueError(
                f"cases.csv row {line}: source_polygon_json must contain four [x,y] points"
            ) from exc
        if len(polygon) != 4 or not all(
            math.isfinite(value) for point in polygon for value in point
        ):
            raise ValueError(f"cases.csv row {line}: invalid source polygon")
        if not all(0 <= x <= width and 0 <= y <= height for x, y in polygon):
            raise ValueError(f"cases.csv row {line}: source polygon is outside the image")
        row = {key: raw.get(key, "").strip() for key in CASE_FIELDS}
        row.update({
            "case_id": case_id,
            "image_path": relative(image_path, repo),
            "target_text": target,
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "source_polygon": polygon,
            "image_sha256": sha256_file(image_path),
            "image_width": width,
            "image_height": height,
            "target_seen_in_stage7": "yes" if target in vocabulary else "no",
        })
        rows.append(row)
    return rows


def padded_polygon(row: dict) -> list[list[int]]:
    polygon = row["source_polygon"]
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    padx = max(MASK_MIN_PADDING_PIXELS, round(width * MASK_PADDING_FRACTION))
    pady = max(MASK_MIN_PADDING_PIXELS, round(height * MASK_PADDING_FRACTION))
    center_x = sum(xs) / len(xs)
    center_y = sum(ys) / len(ys)
    scale_x = (width + 2 * padx) / width
    scale_y = (height + 2 * pady) / height
    return [
        [
            max(0, min(row["image_width"], round(center_x + (x - center_x) * scale_x))),
            max(0, min(row["image_height"], round(center_y + (y - center_y) * scale_y))),
        ]
        for x, y in polygon
    ]


def context_geometry(row: dict, polygon: list[list[int]]) -> dict:
    scene_w, scene_h = row["image_width"], row["image_height"]
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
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
    transformed = [
        [(px - x) * sx + pad_x, (py - y) * sy + pad_y]
        for px, py in polygon
    ]
    return {
        "context_bbox_full_scene": [x, y, x + width, y + height],
        "context_original_size": [width, height],
        "resized_context_size": [resized_w, resized_h],
        "context_content_bbox": [pad_x, pad_y, pad_x + resized_w, pad_y + resized_h],
        "padding_xy": [pad_x, pad_y],
        "input_size": [CANVAS_SIZE, CANVAS_SIZE],
        "input_edit_polygon": transformed,
    }


def edge_letterbox(image: Image.Image, geometry: dict) -> Image.Image:
    width, height = geometry["resized_context_size"]
    x, y = geometry["padding_xy"]
    resized = image.resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE))
    canvas.paste(resized, (x, y))
    if x:
        canvas.paste(resized.crop((0, 0, 1, height)).resize((x, height)), (0, y))
    if CANVAS_SIZE > x + width:
        canvas.paste(
            resized.crop((width - 1, 0, width, height)).resize(
                (CANVAS_SIZE - x - width, height)
            ),
            (x + width, y),
        )
    if y:
        canvas.paste(
            canvas.crop((0, y, CANVAS_SIZE, y + 1)).resize((CANVAS_SIZE, y)),
            (0, 0),
        )
    if CANVAS_SIZE > y + height:
        canvas.paste(
            canvas.crop((0, y + height - 1, CANVAS_SIZE, y + height)).resize(
                (CANVAS_SIZE, CANVAS_SIZE - y - height)
            ),
            (0, y + height),
        )
    return canvas


def prepare_case(repo: Path, p: dict[str, Path], row: dict) -> None:
    folder = p["inputs"] / row["case_id"]
    folder.mkdir(parents=True, exist_ok=True)
    image_path = resolve_path(repo, row["image_path"])
    if sha256_file(image_path) != row["image_sha256"]:
        raise RuntimeError(f"Image changed during preparation: {image_path}")
    polygon = padded_polygon(row)
    geometry = context_geometry(row, polygon)
    fingerprint = {
        "version": VERSION,
        "case_id": row["case_id"],
        "image_path": row["image_path"],
        "image_sha256": row["image_sha256"],
        "image_size": [row["image_width"], row["image_height"]],
        "source_text": row["source_text"],
        "target_text": row["target_text"],
        "source_bbox": [row["x1"], row["y1"], row["x2"], row["y2"]],
        "source_polygon": row["source_polygon"],
        "padded_edit_polygon": polygon,
        "preprocessing": preprocessing_settings(),
    }
    metadata_path = folder / "input.json"
    if metadata_path.is_file():
        old = json.loads(metadata_path.read_text(encoding="utf-8"))
        if old.get("fingerprint") != fingerprint:
            raise RuntimeError(
                f"Input changed for {row['case_id']}. Delete only {folder} and its "
                "Stage 12 output folders if you intentionally changed this case."
            )
        prepared_hashes = old.get("prepared_sha256", {})
        required = ("source.png", "mask.png", "mask_overlay.png", "words.txt")
        if all(
            (folder / name).is_file()
            and sha256_file(folder / name) == prepared_hashes.get(name)
            for name in required
        ):
            return

    with Image.open(image_path) as opened:
        full = opened.convert("RGB")
    context = full.crop(tuple(geometry["context_bbox_full_scene"]))
    source = edge_letterbox(context, geometry)
    mask = Image.new("L", source.size, 0)
    x0, y0, x1, y1 = geometry["context_content_bbox"]
    points = [
        (max(x0, min(x1 - 1, round(x))), max(y0, min(y1 - 1, round(y))))
        for x, y in geometry["input_edit_polygon"]
    ]
    ImageDraw.Draw(mask).polygon(points, fill=255)
    if mask.getbbox() is None:
        raise RuntimeError(f"Mask vanished during preparation: {row['case_id']}")
    tinted = Image.blend(source, Image.new("RGB", source.size, "red"), 0.48)
    overlay = Image.composite(tinted, source, mask)
    save_png(source, folder / "source.png")
    save_png(mask.convert("RGB"), folder / "mask.png")
    save_png(overlay, folder / "mask_overlay.png")
    atomic_text(folder / "words.txt", row["target_text"] + "\n")
    metadata = {
        **fingerprint,
        **geometry,
        "fingerprint": fingerprint,
        "edited_region_bbox": list(mask.getbbox()),
        "prepared_sha256": {
            name: sha256_file(folder / name)
            for name in ("source.png", "mask.png", "mask_overlay.png", "words.txt")
        },
    }
    write_json(metadata_path, metadata)


def build_adapted_engine(repo: Path, p: dict[str, Path]) -> Path:
    source = repo / BASELINE_ENGINE
    adapted_checkpoint = repo / ADAPTED_CHECKPOINT
    if not source.is_file():
        raise FileNotFoundError(f"Missing TextFlux engine: {source}")
    if not adapted_checkpoint.is_file():
        raise FileNotFoundError(
            f"Missing trained Stage 9 LoRA: {adapted_checkpoint}\n"
            "Complete Stage 9 before running this comparison."
        )
    text = source.read_text(encoding="utf-8")
    baseline_directory = BASELINE_CHECKPOINT.parent.as_posix()
    absolute_adapted_directory = adapted_checkpoint.parent.resolve().as_posix()
    count = text.count(baseline_directory)
    if count < 1:
        raise RuntimeError(
            f"Cannot safely patch {source}: it does not contain "
            f"{baseline_directory!r}. Keep the same engine used in Stage 8."
        )
    patched = text.replace(baseline_directory, absolute_adapted_directory)
    header = (
        "# Auto-generated by stage12_textflux.py. Do not edit.\n"
        f"# Source SHA256: {sha256_file(source)}\n"
        f"# Adapted checkpoint SHA256: {sha256_file(adapted_checkpoint)}\n"
    )
    atomic_text(p["adapted_engine"], header + patched)
    return p["adapted_engine"]


def protocol_value(repo: Path, rows: list[dict], adapted_engine: Path) -> dict:
    p = paths(repo)
    return {
        "version": VERSION,
        "purpose": "external exploratory full-scene baseline-versus-Arabic-LoRA test",
        "case_count": len(rows),
        "external_dataset": DATASET_ID,
        "external_dataset_split": "test",
        "external_dataset_file_sha256": DATASET_SHA256,
        "dataset_provenance_sha256": sha256_file(p["dataset_provenance"]),
        "cases_csv_sha256": sha256_file(p["cases"]),
        "prepared_case_fingerprints": {
            row["case_id"]: sha256_file(p["inputs"] / row["case_id"] / "input.json")
            for row in rows
        },
        "baseline_engine": relative(repo / BASELINE_ENGINE, repo),
        "baseline_engine_sha256": sha256_file(repo / BASELINE_ENGINE),
        "baseline_checkpoint": relative(repo / BASELINE_CHECKPOINT, repo),
        "baseline_checkpoint_sha256": sha256_file(repo / BASELINE_CHECKPOINT),
        "adapted_checkpoint": relative(repo / ADAPTED_CHECKPOINT, repo),
        "adapted_checkpoint_sha256": sha256_file(repo / ADAPTED_CHECKPOINT),
        "adapted_engine": relative(adapted_engine, repo),
        "adapted_engine_sha256": sha256_file(adapted_engine),
        "seed": SEED,
        "steps": STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "vae_tiling": VAE_TILING,
        "preprocessing": preprocessing_settings(),
        "selection": "automatic deterministic EvArEST test images, Arabic polygons and unseen targets",
        "claim_scope": "exploratory qualitative external generalization only",
    }


def prepare(repo: Path) -> None:
    p = paths(repo)
    p["root"].mkdir(parents=True, exist_ok=True)
    if not (repo / BASELINE_CHECKPOINT).is_file():
        raise FileNotFoundError(f"Missing Stage 8 baseline checkpoint: {repo / BASELINE_CHECKPOINT}")
    if not (repo / FONT_FILE).is_file():
        raise FileNotFoundError(f"Missing Arabic font: {repo / FONT_FILE}")
    rows = load_cases(repo)
    for index, row in enumerate(rows, start=1):
        prepare_case(repo, p, row)
        print(f"Prepared {index}/{len(rows)}: {row['case_id']}")
    prepared_rows = []
    for row in rows:
        prepared_rows.append({
            key: (f"{row[key]:g}" if key in {"x1", "y1", "x2", "y2"} else row[key])
            for key in PREPARED_FIELDS
        })
    write_csv(p["prepared"], PREPARED_FIELDS, prepared_rows)
    adapted_engine = build_adapted_engine(repo, p)
    protocol = protocol_value(repo, rows, adapted_engine)
    if p["protocol"].is_file():
        old = json.loads(p["protocol"].read_text(encoding="utf-8"))
        if old != protocol:
            raise RuntimeError(
                f"Stage 12 inputs or model files changed after locking: {p['protocol']}\n"
                "Do not mix different external experiments in one output folder."
            )
    else:
        write_json(p["protocol"], protocol)
    refresh_manifest(repo, rows)
    print(f"Stage 12 prepared automatically: {len(rows)} EvArEST full-image cases")
    print("Protocol lock:", p["protocol"])
    print("Next: sbatch sbatch_my_script12.slurm")


def load_prepared(repo: Path) -> list[dict]:
    p = paths(repo)
    if not p["protocol"].is_file() or not p["prepared"].is_file():
        raise RuntimeError("Stage 12 is not prepared. Run: python stage12_textflux.py prepare")
    fields, raw = read_csv(p["prepared"])
    missing = sorted(set(PREPARED_FIELDS).difference(fields))
    if missing:
        raise ValueError("prepared_cases.csv is missing: " + ", ".join(missing))
    rows = []
    for row in raw:
        parsed = dict(row)
        for key in ("x1", "y1", "x2", "y2"):
            parsed[key] = float(parsed[key])
        for key in ("image_width", "image_height"):
            parsed[key] = int(parsed[key])
        image = resolve_path(repo, parsed["image_path"])
        if not image.is_file() or sha256_file(image) != parsed["image_sha256"]:
            raise RuntimeError(f"External image missing or changed: {image}")
        input_json = p["inputs"] / parsed["case_id"] / "input.json"
        if not input_json.is_file():
            raise RuntimeError(f"Missing prepared input: {input_json}")
        rows.append(parsed)
    protocol = json.loads(p["protocol"].read_text(encoding="utf-8"))
    expected = protocol_value(repo, rows, p["adapted_engine"])
    if protocol != expected:
        raise RuntimeError("Stage 12 protocol, inputs, engine or checkpoints changed after prepare.")
    return rows


def output_folder(repo: Path, variant: str, case_id: str) -> Path:
    return paths(repo)["outputs"] / variant / case_id / f"seed_{SEED}"


def output_complete(folder: Path) -> bool:
    return all((folder / name).is_file() for name in REQUIRED_MODEL_OUTPUTS)


def candidate_base_model_dirs(repo: Path) -> list[Path]:
    """Look only in explicit paths and the usual local Hugging Face caches."""
    candidates: list[Path] = []
    explicit = os.environ.get("STAGE12_BASE_MODEL_DIR", "").strip()
    if explicit:
        candidates.append(Path(explicit).expanduser())
    candidates.extend((repo / STAGE_DIR / "base_model",
                       repo / "weights" / "FLUX.1-Fill-dev",
                       repo / "models" / "FLUX.1-Fill-dev"))
    cache_roots: list[Path] = []
    if os.environ.get("HF_HUB_CACHE"):
        cache_roots.append(Path(os.environ["HF_HUB_CACHE"]).expanduser())
    if os.environ.get("HF_HOME"):
        cache_roots.append(Path(os.environ["HF_HOME"]).expanduser() / "hub")
    if os.environ.get("XDG_CACHE_HOME"):
        cache_roots.append(Path(os.environ["XDG_CACHE_HOME"]).expanduser()
                           / "huggingface" / "hub")
    cache_roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    for cache in cache_roots:
        snapshots = cache / "models--black-forest-labs--FLUX.1-Fill-dev" / "snapshots"
        if snapshots.is_dir():
            candidates.extend(sorted(snapshots.iterdir(), reverse=True))
    return candidates


def valid_base_model_dir(path: Path) -> bool:
    """Reject the common case of a cache with only configuration files."""
    if not (path / "model_index.json").is_file():
        return False
    transformer = path / "transformer"
    if not (transformer / "config.json").is_file():
        return False
    if not (any(transformer.glob("*.safetensors"))
            or any(transformer.glob("*.bin"))):
        return False
    for component in ("vae", "text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2"):
        if not (path / component).is_dir():
            return False
    return True


def find_base_model(repo: Path) -> Path:
    candidates = candidate_base_model_dirs(repo)
    explicit = os.environ.get("STAGE12_BASE_MODEL_DIR", "").strip()
    if explicit and not valid_base_model_dir(Path(explicit).expanduser()):
        raise RuntimeError(
            f"STAGE12_BASE_MODEL_DIR={explicit!r} is not a complete FLUX.1-Fill-dev "
            "Diffusers directory (model_index.json, transformer weights, and components)."
        )
    for candidate in candidates:
        if valid_base_model_dir(candidate):
            return candidate.resolve()
    raise RuntimeError(
        "Stage 12 cannot find a complete local black-forest-labs/FLUX.1-Fill-dev "
        "base model. The Stage 8/9 LoRA files do not contain the base model. "
        "The compute node may lack network access, authentication, or the cache "
        "used by earlier jobs. On a node with Hugging Face access, first accept "
        "the model's access conditions, then download its complete snapshot to "
        "a persistent shared directory with huggingface_hub.snapshot_download. "
        "Set STAGE12_BASE_MODEL_DIR to that directory in the SLURM file, or "
        "point it at an already complete local snapshot. Run "
        "'python stage12_textflux.py preflight' before resubmitting."
    )


def load_engine(path: Path, variant: str, base_model_dir: Path):
    name = f"stage12_{variant}_engine_{os.getpid()}"
    source = path.read_text(encoding="utf-8")
    # Replace only these two exact upstream model literals in memory; the
    # TextFlux engine file and LoRA checkpoint on disk remain byte-identical.
    from_literals = (
        f'"{BASE_MODEL_ID}/transformer"', f"'{BASE_MODEL_ID}/transformer'",
        f'"{BASE_MODEL_ID}"', f"'{BASE_MODEL_ID}'",
    )
    for literal in from_literals[:2]:
        source = source.replace(literal, repr(str(base_model_dir / "transformer")))
    for literal in from_literals[2:]:
        source = source.replace(literal, repr(str(base_model_dir)))
    if BASE_MODEL_ID in source:
        raise RuntimeError(
            f"Engine {path} still references {BASE_MODEL_ID}; cannot guarantee "
            "offline base model use. Inspect its load_flux_pipeline function."
        )
    module = types.ModuleType(name)
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    for required in ("process_normal_mode", "load_flux_pipeline", "run_inference"):
        if not callable(getattr(module, required, None)):
            raise RuntimeError(f"TextFlux engine lacks {required}: {path}")
    return module


def configure_engine(engine) -> None:
    loader = engine.load_flux_pipeline
    inference = engine.run_inference
    configured: set[int] = set()

    def load_with_tiling():
        pipe = loader()
        if id(pipe) not in configured:
            enable = getattr(pipe.vae, "enable_tiling", None)
            if VAE_TILING and not callable(enable):
                raise RuntimeError("This VAE does not support enable_tiling().")
            if VAE_TILING:
                enable()
            configured.add(id(pipe))
            print("TextFlux pipeline ready; VAE tiling enabled.", flush=True)
        return pipe

    def bounded_inference(image_input, mask_input, *args, **kwargs):
        if isinstance(image_input, (str, Path)):
            with Image.open(image_input) as image:
                width, height = image.size
        else:
            width, height = image_input.size
        if width > CANVAS_SIZE or width * height > MAX_COMBINED_PIXELS:
            raise RuntimeError(f"Combined TextFlux input exceeds memory policy: {(width, height)}")
        return inference(image_input, mask_input, *args, **kwargs)

    engine.load_flux_pipeline = load_with_tiling
    engine.run_inference = bounded_inference


def mapped_result_bbox(bbox, input_size, rendered_height, result_size) -> tuple[int, int, int, int]:
    iw, ih = input_size
    rw, rh = result_size
    sx, sy = rw / iw, rh / (ih + rendered_height)
    left, top, right, bottom = bbox
    mapped = (
        max(0, math.floor(left * sx)),
        max(0, math.floor((top + rendered_height) * sy)),
        min(rw, math.ceil(right * sx)),
        min(rh, math.ceil((bottom + rendered_height) * sy)),
    )
    if mapped[2] <= mapped[0] or mapped[3] <= mapped[1]:
        raise RuntimeError(f"Empty mapped output box: {mapped}")
    return mapped


def reconstruct_full_scene(
    repo: Path, row: dict, metadata: dict, generated_context: Image.Image
) -> Image.Image:
    image_path = resolve_path(repo, row["image_path"])
    with Image.open(image_path) as opened:
        full = opened.convert("RGB")
    x0, y0, x1, y1 = metadata["context_bbox_full_scene"]
    resized = generated_context.convert("RGB").resize(
        (x1 - x0, y1 - y0), Image.Resampling.LANCZOS
    )
    local_mask = Image.new("L", (x1 - x0, y1 - y0), 0)
    local_points = [
        (round(px - x0), round(py - y0))
        for px, py in metadata["padded_edit_polygon"]
    ]
    ImageDraw.Draw(local_mask).polygon(local_points, fill=255)
    original_context = full.crop((x0, y0, x1, y1))
    composited = Image.composite(resized, original_context, local_mask)
    full.paste(composited, (x0, y0))
    return full


def worker(repo: Path, variant: str, limit: int | None, fail_fast: bool) -> None:
    if Path(sys.prefix).name != CONDA_ENV_NAME:
        raise RuntimeError(f"Activate {CONDA_ENV_NAME}; current Python is {sys.executable}")
    rows = load_prepared(repo)
    selected = rows if limit is None else rows[:limit]
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is missing from arabic_textflux.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is visible. Submit the Stage 12 SLURM script.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The allocated GPU does not support BF16 TextFlux inference.")
    if not features.check("raqm"):
        raise RuntimeError("Pillow lacks Raqm; Arabic glyph shaping would be invalid.")
    base_model_dir = find_base_model(repo)
    engine_path = repo / BASELINE_ENGINE if variant == "baseline" else paths(repo)["adapted_engine"]
    protocol = json.loads(paths(repo)["protocol"].read_text(encoding="utf-8"))
    engine = load_engine(engine_path, variant, base_model_dir)
    configure_engine(engine)
    print(f"Variant: {variant}; GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Base model: {base_model_dir}", flush=True)
    failures: list[str] = []
    active_folder: Path | None = None
    active_metadata: dict | None = None
    active_row: dict | None = None

    def save_results(result, crop, mask, scene, rendered, words_file, mode):
        nonlocal active_folder, active_metadata, active_row
        if active_folder is None or active_metadata is None or active_row is None:
            raise RuntimeError("No active Stage 12 case.")
        if mode != "singleline" or list(scene.size) != active_metadata["input_size"]:
            raise RuntimeError("Unexpected TextFlux geometry or mode.")
        canvas_bbox = mapped_result_bbox(
            (0, 0, scene.width, scene.height), scene.size, rendered.height, result.size
        )
        output_canvas = result.crop(canvas_bbox)
        edited_bbox = mapped_result_bbox(
            active_metadata["edited_region_bbox"], scene.size, rendered.height, result.size
        )
        content_bbox = mapped_result_bbox(
            active_metadata["context_content_bbox"], scene.size, rendered.height, result.size
        )
        generated_context = result.crop(content_bbox)
        active_folder.mkdir(parents=True, exist_ok=True)
        save_png(result, active_folder / "result.png")
        save_png(output_canvas, active_folder / "crop.png")
        save_png(mask, active_folder / "mask.png")
        save_png(scene, active_folder / "ori.png")
        save_png(rendered, active_folder / "rendered.png")
        save_png(result.crop(edited_bbox), active_folder / "edited_region.png")
        save_png(generated_context, active_folder / "generated_context.png")
        full = reconstruct_full_scene(repo, active_row, active_metadata, generated_context)
        save_png(full, active_folder / "full_scene.png")
        temporary = active_folder / "words.txt.partial"
        shutil.copyfile(words_file, temporary)
        os.replace(temporary, active_folder / "words.txt")

    engine.save_results = save_results
    # Trigger the model load once. A missing base model or inaccessible cache
    # should stop this job before it creates 20 identical per-case failures.
    try:
        engine.load_flux_pipeline()
    except (OSError, FileNotFoundError) as exc:
        raise RuntimeError(
            f"Could not load the local FLUX.1-Fill-dev model at {base_model_dir}. "
            "Check that the snapshot contains all components and that its "
            "symlinks resolve on this compute node."
        ) from exc
    for index, row in enumerate(selected, start=1):
        case_id = row["case_id"]
        folder = output_folder(repo, variant, case_id)
        if output_complete(folder):
            print(f"SKIP {index}/{len(selected)} {variant}: {case_id}", flush=True)
            continue
        active_folder = folder
        active_row = row
        input_folder = paths(repo)["inputs"] / case_id
        active_metadata = json.loads((input_folder / "input.json").read_text(encoding="utf-8"))
        started = time.monotonic()
        started_utc = utc_now()
        print(f"RUN {index}/{len(selected)} {variant}: {case_id} -> {row['target_text']}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.inference_mode():
                engine.process_normal_mode(
                    str(input_folder / "source.png"),
                    str(input_folder / "mask.png"),
                    str(input_folder / "words.txt"),
                    STEPS,
                    GUIDANCE_SCALE,
                    SEED,
                )
            missing = [name for name in REQUIRED_MODEL_OUTPUTS[:-1] if not (folder / name).is_file()]
            if missing:
                raise RuntimeError("TextFlux did not save: " + ", ".join(missing))
            run_value = {
                "version": VERSION,
                "case_id": case_id,
                "variant": variant,
                "target_text": row["target_text"],
                "seed": SEED,
                "steps": STEPS,
                "guidance_scale": GUIDANCE_SCALE,
                "engine_sha256": sha256_file(engine_path),
                "checkpoint_sha256": protocol[f"{variant}_checkpoint_sha256"],
                "base_model_local_path": str(base_model_dir),
                "base_model_index_sha256": sha256_file(base_model_dir / "model_index.json"),
                "input_json_sha256": sha256_file(input_folder / "input.json"),
                "started_utc": started_utc,
                "finished_utc": utc_now(),
                "seconds": round(time.monotonic() - started, 3),
                "peak_gpu_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "full_scene_sha256": sha256_file(folder / "full_scene.png"),
            }
            write_json(folder / "run.json", run_value)
            if (folder / "error.json").exists():
                (folder / "error.json").unlink()
            print(f"DONE {variant}: {case_id}", flush=True)
        except Exception as exc:
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / "error.json", {
                "case_id": case_id,
                "variant": variant,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "finished_utc": utc_now(),
            })
            failures.append(case_id)
            print(f"FAILED {variant} {case_id}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            if fail_fast or isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
        finally:
            gc.collect()
            torch.cuda.empty_cache()
            refresh_manifest(repo, rows)
    if failures:
        raise RuntimeError(f"{variant} failed for {len(failures)} case(s): {', '.join(failures)}")


def run(repo: Path, variant: str, limit: int | None, fail_fast: bool) -> None:
    rows = load_prepared(repo)
    selected = rows if limit is None else rows[:limit]
    base_model_dir = find_base_model(repo)
    print("Verified local base model candidate:", base_model_dir)
    variants = ("baseline", "adapted") if variant == "both" else (variant,)
    for name in variants:
        pending = sum(not output_complete(output_folder(repo, name, row["case_id"])) for row in selected)
        print(f"{name}: {pending} pending of {len(selected)} selected")
        if not pending:
            continue
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", name]
        if limit is not None:
            command += ["--limit", str(limit)]
        if fail_fast:
            command.append("--fail-fast")
        subprocess.run(command, cwd=repo, check=True)
    refresh_manifest(repo, rows)
    make_contact_sheets(repo, rows)
    complete = sum(
        output_complete(output_folder(repo, name, row["case_id"]))
        for name in ("baseline", "adapted") for row in rows
    )
    print(f"Generation complete: {complete}/{2 * len(rows)} model outputs")
    if complete == 2 * len(rows):
        print("Next: python stage12_textflux.py make-review")


def refresh_manifest(repo: Path, rows: list[dict] | None = None) -> None:
    p = paths(repo)
    if rows is None:
        try:
            rows = load_prepared(repo)
        except Exception:
            return
    manifest = []
    for row in rows:
        for variant in ("baseline", "adapted"):
            folder = output_folder(repo, variant, row["case_id"])
            error = ""
            if (folder / "error.json").is_file():
                try:
                    error = json.loads((folder / "error.json").read_text(encoding="utf-8")).get("error", "")
                except Exception:
                    error = "unreadable error.json"
            manifest.append({
                "case_id": row["case_id"],
                "target_text": row["target_text"],
                "variant": variant,
                "status": "complete" if output_complete(folder) else ("failed" if error else "pending"),
                "full_scene_path": relative(folder / "full_scene.png", repo) if (folder / "full_scene.png").is_file() else "",
                "error": error,
            })
    write_csv(
        p["run_manifest"],
        ("case_id", "target_text", "variant", "status", "full_scene_path", "error"),
        manifest,
    )


def fit_panel(path: Path, width: int, height: int) -> Image.Image:
    panel = Image.new("RGB", (width, height), "#eeeeee")
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    image.thumbnail((width, height), Image.Resampling.LANCZOS)
    panel.paste(image, ((width - image.width) // 2, (height - image.height) // 2))
    return panel


def font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def make_contact_sheets(repo: Path, rows: list[dict]) -> None:
    p = paths(repo)
    p["contacts"].mkdir(parents=True, exist_ok=True)
    per_page = 4
    for page_start in range(0, len(rows), per_page):
        page_rows = rows[page_start:page_start + per_page]
        sheet = Image.new("RGB", (1500, len(page_rows) * 360 + 55), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((20, 15), "Stage 12 full-scene outputs: source | baseline | adapted", fill="black", font=font(24))
        for offset, row in enumerate(page_rows):
            y = 55 + offset * 360
            input_folder = p["inputs"] / row["case_id"]
            metadata = json.loads((input_folder / "input.json").read_text(encoding="utf-8"))
            source_path = resolve_path(repo, row["image_path"])
            with Image.open(source_path) as opened:
                source = opened.convert("RGB")
            overlay = source.copy()
            ImageDraw.Draw(overlay).polygon(
                [tuple(point) for point in metadata["padded_edit_polygon"]],
                outline="red", width=max(3, round(min(source.size) / 300)),
            )
            source_temp = p["contacts"] / ".source_preview.jpg"
            save_jpeg(overlay, source_temp, quality=92)
            panels = [source_temp]
            for variant in ("baseline", "adapted"):
                panels.append(output_folder(repo, variant, row["case_id"]) / "full_scene.png")
            for column, panel_path in enumerate(panels):
                if panel_path.is_file():
                    sheet.paste(fit_panel(panel_path, 470, 285), (10 + column * 495, y + 45))
            draw.text((15, y + 8), f"{row['case_id']}  target: {row['target_text']}", fill="black", font=font(20))
            if source_temp.exists():
                source_temp.unlink()
        save_jpeg(sheet, p["contacts"] / f"contact_{page_start // per_page + 1:02d}.jpg", 94)


def review_assignment(rows: list[dict]) -> dict:
    rng = random.Random("textflux-stage12-blind-order-v1")
    answer = {}
    for index, row in enumerate(rows, start=1):
        if rng.random() < 0.5:
            a, b = "baseline", "adapted"
        else:
            a, b = "adapted", "baseline"
        answer[f"review_{index:02d}"] = {
            "case_id": row["case_id"], "target_text": row["target_text"],
            "a": a, "b": b,
        }
    return answer


def source_overlay(repo: Path, row: dict) -> Image.Image:
    p = paths(repo)
    metadata = json.loads((p["inputs"] / row["case_id"] / "input.json").read_text(encoding="utf-8"))
    with Image.open(resolve_path(repo, row["image_path"])) as opened:
        image = opened.convert("RGB")
    draw = ImageDraw.Draw(image)
    width = max(3, round(min(image.size) / 300))
    draw.polygon([tuple(point) for point in metadata["padded_edit_polygon"]], outline="red", width=width)
    return image


def review_html(rows: list[dict]) -> str:
    payload = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stage 12 blinded full-scene review</title>
<style>
body{{font:16px system-ui,sans-serif;max-width:1500px;margin:1.5rem auto;padding:0 1rem;color:#202124}}
.notice{{background:#fff4cc;border-radius:9px;padding:1rem;line-height:1.45}}
.card{{border:1px solid #bbb;border-radius:10px;padding:1rem;margin:1.4rem 0}}
.target{{font-size:2rem;direction:rtl;text-align:center;font-weight:700}}
.images{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}}
figure{{margin:0}} figcaption{{font-weight:700;text-align:center;margin:.35rem}}
img{{display:block;width:100%;height:430px;object-fit:contain;background:#eee;border:1px solid #ccc}}
.fields{{display:grid;grid-template-columns:repeat(4,minmax(150px,1fr));gap:10px;margin-top:1rem}}
label{{font-weight:600}} select,textarea{{display:block;width:100%;box-sizing:border-box;margin-top:.3rem;padding:.45rem;font:inherit}}
textarea{{min-height:4rem}} button{{padding:.75rem 1rem;font-size:1rem;cursor:pointer}}
@media(max-width:900px){{.images,.fields{{grid-template-columns:1fr}} img{{height:auto;max-height:70vh}}}}
</style></head><body>
<h1>Stage 12 blinded Arabic full-scene review</h1>
<p class="notice">The red outline in Source marks the word being replaced; it is not present in A or B. A and B are anonymous. Judge the complete scene, but zoom/open an image if needed to inspect Arabic dots and joins. “Exact” means the visible output spells the target exactly. “Readable” means a native reader can confidently read it. Do not open private_answer_key.json until after downloading the completed CSV.</p>
<button id="download" type="button">Download completed review.csv</button>
<p id="progress"></p><main id="cards"></main>
<script type="application/json" id="payload">{payload}</script>
<script>
const rows=JSON.parse(document.getElementById('payload').textContent);
const cards=document.getElementById('cards');
const answerOptions=[['','Select'],['yes','Yes'],['no','No'],['uncertain','Uncertain']];
const preferenceOptions=[['','Select'],['a','A'],['b','B'],['tie','Tie'],['uncertain','Uncertain']];
const fields=[
 ['a_exact','A exact?',answerOptions],['b_exact','B exact?',answerOptions],
 ['a_readable','A readable?',answerOptions],['b_readable','B readable?',answerOptions],
 ['a_dots','A dots correct?',answerOptions],['b_dots','B dots correct?',answerOptions],
 ['a_joins','A joins correct?',answerOptions],['b_joins','B joins correct?',answerOptions],
 ['preference','Overall preference',preferenceOptions]
];
function addSelect(parent,row,key,label,options){{
 const wrap=document.createElement('label');wrap.textContent=label;
 const select=document.createElement('select');
 for(const [value,text] of options){{const o=document.createElement('option');o.value=value;o.textContent=text;select.append(o)}}
 select.value=row[key]||'';select.addEventListener('change',()=>{{row[key]=select.value;progress()}});
 wrap.append(select);parent.append(wrap);
}}
for(const row of rows){{
 const card=document.createElement('section');card.className='card';
 const h=document.createElement('h2');h.textContent=row.review_id;card.append(h);
 const target=document.createElement('div');target.className='target';target.textContent=row.target_text;card.append(target);
 const images=document.createElement('div');images.className='images';
 for(const [label,key] of [['Source','source_image'],['A','a_image'],['B','b_image']]){{
  const figure=document.createElement('figure');const caption=document.createElement('figcaption');caption.textContent=label;
  const link=document.createElement('a');link.href=row[key];link.target='_blank';
  const img=document.createElement('img');img.src=row[key];img.alt=row.review_id+' '+label;link.append(img);figure.append(caption,link);images.append(figure);
 }}
 card.append(images);const box=document.createElement('div');box.className='fields';
 for(const item of fields)addSelect(box,row,...item);
 const notes=document.createElement('label');notes.textContent='Notes (optional)';const ta=document.createElement('textarea');ta.value=row.notes||'';ta.addEventListener('input',()=>row.notes=ta.value);notes.append(ta);box.append(notes);
 card.append(box);cards.append(card);
}}
function progress(){{const done=rows.filter(r=>fields.every(f=>(r[f[0]]||'').trim())).length;document.getElementById('progress').textContent=done+' of '+rows.length+' cases complete.'}}
progress();
document.getElementById('download').addEventListener('click',()=>{{
 const columns={json.dumps(list(REVIEW_FIELDS))};const esc=v=>'"'+String(v??'').replaceAll('"','""')+'"';
 const lines=[columns,...rows.map(r=>columns.map(k=>r[k]??''))];
 const csv='\uFEFF'+lines.map(r=>r.map(esc).join(',')).join('\\r\\n')+'\\r\\n';
 const url=URL.createObjectURL(new Blob([csv],{{type:'text/csv;charset=utf-8'}}));
 const a=document.createElement('a');a.href=url;a.download='review.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),3000);
}});
</script></body></html>'''


def make_review(repo: Path) -> None:
    p = paths(repo)
    rows = load_prepared(repo)
    incomplete = [
        f"{variant}/{row['case_id']}"
        for row in rows for variant in ("baseline", "adapted")
        if not output_complete(output_folder(repo, variant, row["case_id"]))
    ]
    if incomplete:
        raise RuntimeError(
            f"Cannot create review: {len(incomplete)} model outputs are incomplete. "
            "Resubmit the SLURM job. First missing: " + ", ".join(incomplete[:5])
        )
    expected_key = review_assignment(rows)
    if p["answer_key"].is_file():
        existing = json.loads(p["answer_key"].read_text(encoding="utf-8"))
        if existing.get("assignments") != expected_key:
            raise RuntimeError("Existing Stage 12 answer key does not match current cases.")
    else:
        write_json(p["answer_key"], {
            "version": VERSION,
            "warning": "Keep private until review.csv is complete.",
            "assignments": expected_key,
        })
    p["review_assets"].mkdir(parents=True, exist_ok=True)
    review_rows = []
    for review_id, assignment in expected_key.items():
        row = next(item for item in rows if item["case_id"] == assignment["case_id"])
        source_name = f"{review_id}_source.jpg"
        a_name = f"{review_id}_a.jpg"
        b_name = f"{review_id}_b.jpg"
        save_jpeg(source_overlay(repo, row), p["review_assets"] / source_name, 96)
        for label, variant, filename in (
            ("a", assignment["a"], a_name), ("b", assignment["b"], b_name)
        ):
            del label
            with Image.open(output_folder(repo, variant, row["case_id"]) / "full_scene.png") as opened:
                save_jpeg(opened.convert("RGB"), p["review_assets"] / filename, 96)
        review_rows.append({
            "review_id": review_id,
            "target_text": row["target_text"],
            "source_image": f"assets/{source_name}",
            "a_image": f"assets/{a_name}",
            "b_image": f"assets/{b_name}",
            **{key: "" for key in REVIEW_FIELDS if key not in {"review_id", "target_text"}},
        })
    if p["review_csv"].is_file():
        _fields, existing_rows = read_csv(p["review_csv"])
        existing_ids = [row.get("review_id", "") for row in existing_rows]
        if existing_ids != [row["review_id"] for row in review_rows]:
            raise RuntimeError("Existing review.csv belongs to a different Stage 12 sample.")
        for new, old in zip(review_rows, existing_rows):
            for key in REVIEW_FIELDS:
                if key not in {"review_id", "target_text"}:
                    new[key] = old.get(key, "")
    write_csv(p["review_csv"], REVIEW_FIELDS, review_rows)
    atomic_text(p["review_html"], review_html(review_rows))
    if p["bundle"].exists():
        p["bundle"].unlink()
    with zipfile.ZipFile(p["bundle"], "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(p["review"].rglob("*")):
            if file.is_file():
                archive.write(file, file.relative_to(p["review"]))
    print("Blinded full-scene review:", p["review_html"])
    print("Portable review bundle:", p["bundle"])
    print("Private key (do not open yet):", p["answer_key"])
    print("After review, replace review/review.csv with the downloaded file and run report.")


def validate_review(repo: Path) -> tuple[list[dict], dict]:
    p = paths(repo)
    if not p["review_csv"].is_file() or not p["answer_key"].is_file():
        raise RuntimeError("Create the review first: python stage12_textflux.py make-review")
    fields, rows = read_csv(p["review_csv"])
    missing = sorted(set(REVIEW_FIELDS).difference(fields))
    if missing:
        raise ValueError("review.csv is missing columns: " + ", ".join(missing))
    key = json.loads(p["answer_key"].read_text(encoding="utf-8"))["assignments"]
    expected_ids = set(key)
    actual_ids = {row["review_id"].strip() for row in rows}
    if actual_ids != expected_ids or len(rows) != len(expected_ids):
        raise ValueError("review.csv rows do not match the private answer key.")
    blanks = []
    invalid = []
    for row in rows:
        rid = row["review_id"].strip()
        for field in REVIEW_FIELDS[2:10]:
            value = row.get(field, "").strip().lower()
            if not value:
                blanks.append(f"{rid}:{field}")
            elif value not in ANSWER_VALUES:
                invalid.append(f"{rid}:{field}={value!r}")
            row[field] = value
        preference = row.get("preference", "").strip().lower()
        if not preference:
            blanks.append(f"{rid}:preference")
        elif preference not in PREFERENCE_VALUES:
            invalid.append(f"{rid}:preference={preference!r}")
        row["preference"] = preference
    if invalid:
        raise ValueError("Invalid review answers: " + ", ".join(invalid[:10]))
    if blanks:
        raise RuntimeError(
            f"Review is incomplete: {len(blanks)} required answers are blank. "
            "First blanks: " + ", ".join(blanks[:10])
        )
    return rows, key


def report(repo: Path) -> None:
    p = paths(repo)
    review_rows, key = validate_review(repo)
    prepared = {row["case_id"]: row for row in load_prepared(repo)}
    metrics = {
        variant: {
            measure: {"yes": 0, "no": 0, "uncertain": 0}
            for measure in ("exact", "readable", "dots", "joins")
        }
        for variant in ("baseline", "adapted")
    }
    preference = {"baseline": 0, "adapted": 0, "tie": 0, "uncertain": 0}
    decoded = []
    for row in review_rows:
        assignment = key[row["review_id"]]
        decoded_row = {
            "review_id": row["review_id"],
            "case_id": assignment["case_id"],
            "target_text": row["target_text"],
            "target_seen_in_stage7": prepared[assignment["case_id"]]["target_seen_in_stage7"],
        }
        for side in ("a", "b"):
            variant = assignment[side]
            for measure in ("exact", "readable", "dots", "joins"):
                value = row[f"{side}_{measure}"]
                metrics[variant][measure][value] += 1
                decoded_row[f"{variant}_{measure}"] = value
        raw_preference = row["preference"]
        if raw_preference in {"a", "b"}:
            decoded_preference = assignment[raw_preference]
        else:
            decoded_preference = raw_preference
        preference[decoded_preference] += 1
        decoded_row["preference"] = decoded_preference
        decoded_row["notes"] = row.get("notes", "")
        decoded.append(decoded_row)

    n = len(review_rows)
    lines = [
        "Stage 12 TextFlux EvArEST external full-scene qualitative test",
        f"Automatically selected EvArEST test cases: {n}",
        f"Settings: seed={SEED}; steps={STEPS}; guidance={GUIDANCE_SCALE}",
        "Models: unchanged TextFlux baseline vs Stage 9 Arabic LoRA",
        "Review: blinded A/B using reconstructed full-resolution scenes",
        "",
    ]
    for measure in ("exact", "readable", "dots", "joins"):
        base = metrics["baseline"][measure]
        adapted = metrics["adapted"][measure]
        lines.append(
            f"{measure}: baseline yes={base['yes']}/{n} ({base['yes']/n:.3f}); "
            f"adapted yes={adapted['yes']}/{n} ({adapted['yes']/n:.3f}); "
            f"change={(adapted['yes']-base['yes'])/n:+.3f}; "
            f"uncertain baseline={base['uncertain']}, adapted={adapted['uncertain']}"
        )
    lines += [
        "",
        "Overall preference: " + ", ".join(f"{key}={value}" for key, value in preference.items()),
        f"Targets found exactly in current Stage 7 CSV vocabulary: "
        f"{sum(row['target_seen_in_stage7'] == 'yes' for row in prepared.values())}/{n}",
        "",
        "COMPLETE: the optional external qualitative check is finished.",
        "Do not combine these percentages with the locked Stage 10/11 test results.",
        "Cases were deterministically selected from eligible EvArEST test images; this is a small supplementary sample, not a new benchmark.",
        "Use representative full-scene examples and this table only as supplementary evidence.",
        "No additional model training or experiment stage is required; proceed to paper writing.",
    ]
    write_json(p["metrics"], {
        "version": VERSION,
        "case_count": n,
        "metrics": metrics,
        "preference": preference,
        "decoded_cases": decoded,
        "claim_scope": "exploratory deterministic 20-case EvArEST external qualitative test",
    })
    atomic_text(p["summary"], "\n".join(lines) + "\n")
    print("\n".join(lines))
    print("Saved:", p["summary"])


def status(repo: Path) -> None:
    p = paths(repo)
    print("Stage 12 automatic EvArEST full-scene test")
    print("Folder:", p["root"])
    if not p["cases"].is_file():
        print("NOT PREPARED. The prepare action will download and select EvArEST automatically.")
        print("Next: python stage12_textflux.py prepare")
        return
    print("Cases template:", p["cases"])
    if not p["protocol"].is_file():
        print("Cases downloaded and selected; next: python stage12_textflux.py prepare")
        return
    rows = load_prepared(repo)
    for variant in ("baseline", "adapted"):
        complete = sum(output_complete(output_folder(repo, variant, row["case_id"])) for row in rows)
        print(f"{variant}: {complete}/{len(rows)} complete")
    if p["summary"].is_file():
        print("COMPLETE. Summary:", p["summary"])
    elif p["review_html"].is_file():
        print("Review page:", p["review_html"])
        print("After filling/downloading CSV: python stage12_textflux.py report")
    else:
        print("Next: sbatch sbatch_my_script12.slurm")


def preflight(repo: Path) -> None:
    """Check local model files before submitting any generation cases."""
    p = paths(repo)
    if not p["protocol"].is_file():
        print("Stage 12 inputs are not prepared; the SLURM script prepares them.")
    model = find_base_model(repo)
    print("Found FLUX.1-Fill-dev snapshot:", model)
    print("model_index.json SHA-256:", sha256_file(model / "model_index.json"))
    print("The model components are present. GPU loading is checked once at job start.")


def main() -> None:
    repo = Path(__file__).resolve().parent
    os.chdir(repo)
    # Private worker mode is used so baseline GPU memory is fully released
    # before the adapted model is loaded in a separate process.
    if "--worker" in sys.argv:
        worker_parser = argparse.ArgumentParser(add_help=False)
        worker_parser.add_argument("--worker", choices=("baseline", "adapted"), required=True)
        worker_parser.add_argument("--limit", type=int, default=None)
        worker_parser.add_argument("--fail-fast", action="store_true")
        args = worker_parser.parse_args()
        worker(repo, args.worker, args.limit, args.fail_fast)
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", nargs="?", default="status",
        choices=("status", "init", "prepare", "preflight", "run", "make-review", "report"),
    )
    parser.add_argument("--variant", choices=("both", "baseline", "adapted"), default="both")
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test only the first N cases")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.action == "status":
        status(repo)
    elif args.action == "init":
        init_stage(repo)
    elif args.action == "prepare":
        prepare(repo)
    elif args.action == "preflight":
        preflight(repo)
    elif args.action == "run":
        run(repo, args.variant, args.limit, args.fail_fast)
    elif args.action == "make-review":
        make_review(repo)
    elif args.action == "report":
        report(repo)


if __name__ == "__main__":
    main()
