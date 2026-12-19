"""Stage 7: acquire, audit, review, and lock the Arabic experiment data.

This stage uses the official STIPLAR Arabic train/evaluation archives.  It does
not train TextFlux and it never changes the raw dataset.  Its purpose is to
produce immutable manifests for the actual experiments that begin in Stage 8.

Typical use from the TextFlux repository root:

    python stage7_textflux.py download
    sbatch stage7_textflux.slurm
    # inspect contact_sheets and fill stage7_arabic_dataset/prepared/review.csv
    python stage7_textflux.py report

Running the script without an action prints the current Stage 7 status.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import tarfile
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont, features


STAGE_DIR = "stage7_arabic_dataset"
DATASET_REPO = "yongchoooon/STIPLAR"
ARCHIVES = {
    "train": "STIPLAR/STIPLAR-ar.tar.xz",
    "eval": "STIPLAR-eval/STIPLAR-ar-eval.tar.xz",
}
MIN_ARCHIVE_BYTES = {
    "train": 5_000_000_000,
    "eval": 650_000_000,
}
EXPECTED_PAIRS = {"train": 5335, "eval": 981}
EXPECTED_VERSION = "STIPLAR version 3 (2025-08-24)"
VALIDATION_PERCENT = 10
CORE_TEST_SIZE = 200
REVIEW_SIZE = 60
SPLIT_SEED = "textflux-arabic-stage7-v1"
MIN_FREE_GIB_FOR_DOWNLOAD = 30
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

PAIR_FIELDS = (
    "pair_id", "official_split", "research_split", "group_id",
    "source_crop", "target_crop", "full_scene", "source_text", "target_text",
    "source_width", "source_height", "target_width", "target_height",
    "source_sha256", "target_sha256", "target_nfc", "contains_arabic",
    "has_diacritics", "has_lam_alef", "has_dot_letters", "has_digits",
    "has_mixed_latin", "has_nonjoining_letter", "structural_tags",
)
REVIEW_FIELDS = (
    "pair_id", "target_text", "source_crop", "target_crop",
    "label_correct_yes_no", "pair_style_matched_yes_no",
    "image_quality_ok_yes_no", "notes",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(text: str) -> str:
    return hashlib.sha256((SPLIT_SEED + "\0" + text).encode("utf-8")).hexdigest()


def relative(path: Path, repo: Path) -> str:
    try:
        return path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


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
        writer = csv.DictWriter(stream, fieldnames=tuple(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def stage_paths(repo: Path) -> dict[str, Path]:
    root = repo / STAGE_DIR
    return {
        "root": root,
        "raw": root / "raw",
        "extracted": root / "extracted",
        "prepared": root / "prepared",
        "contacts": root / "prepared" / "contact_sheets",
    }


def archive_path(raw: Path, remote_name: str) -> Path:
    # Keep the repository-relative subdirectory returned by hf_hub_download.
    # This avoids making a second multi-gigabyte copy of each archive.
    return raw / Path(remote_name)


def print_status(repo: Path) -> None:
    paths = stage_paths(repo)
    print("Stage 7 Arabic dataset status")
    print("Root:", paths["root"])
    for split, remote_name in ARCHIVES.items():
        archive = archive_path(paths["raw"], remote_name)
        marker = paths["extracted"] / split / ".stage7_extract_complete.json"
        print(
            f"{split}: archive={'yes' if archive.is_file() else 'no'}; "
            f"extracted={'yes' if marker.is_file() else 'no'}"
        )
    prepared = paths["prepared"]
    print("Prepared manifests:", "yes" if (prepared / "audit_summary.json").is_file() else "no")
    print("Dataset lock:", "yes" if (prepared / "dataset_lock.json").is_file() else "no")
    print("Final Stage 7 report:", "yes" if (prepared / "stage7_summary.txt").is_file() else "no")
    if not all(archive_path(paths["raw"], name).is_file() for name in ARCHIVES.values()):
        print("Next command: python stage7_textflux.py download")
    elif not all((paths["extracted"] / split / ".stage7_extract_complete.json").is_file()
                 for split in ARCHIVES):
        print("Next command: sbatch stage7_textflux.slurm")
    elif not (prepared / "audit_summary.json").is_file():
        print("Next command: python stage7_textflux.py prepare")
    else:
        print("Next: inspect prepared/contact_sheets, fill prepared/review.csv, then run report.")


def require_download_space(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    required = MIN_FREE_GIB_FOR_DOWNLOAD * 1024**3
    if free < required:
        raise RuntimeError(
            f"Only {free / 1024**3:.1f} GiB is free. Stage 7 requires at least "
            f"{MIN_FREE_GIB_FOR_DOWNLOAD} GiB before downloading and extracting STIPLAR Arabic."
        )


def download_archives(repo: Path) -> None:
    paths = stage_paths(repo)
    require_download_space(paths["root"])
    paths["raw"].mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is missing. Activate arabic_textflux and install it with: "
            "python -m pip install huggingface_hub"
        ) from exc

    records = []
    for split, remote_name in ARCHIVES.items():
        destination = archive_path(paths["raw"], remote_name)
        if destination.is_file() and destination.stat().st_size >= MIN_ARCHIVE_BYTES[split]:
            print(f"SKIP {split}: {destination} already exists", flush=True)
            downloaded = destination
        else:
            if destination.exists():
                raise RuntimeError(
                    f"A partial or invalid archive exists at {destination}. Move it aside before retrying."
                )
            print(f"DOWNLOAD {split}: {DATASET_REPO}/{remote_name}", flush=True)
            result = hf_hub_download(
                repo_id=DATASET_REPO,
                filename=remote_name,
                repo_type="dataset",
                local_dir=str(paths["raw"]),
            )
            downloaded = Path(result)
            if downloaded.resolve() != destination.resolve():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(downloaded, destination)
                downloaded = destination
        size = downloaded.stat().st_size
        if size < MIN_ARCHIVE_BYTES[split]:
            raise RuntimeError(f"Downloaded {split} archive is unexpectedly small: {size} bytes")
        print(f"HASH {split}: {size / 1024**3:.2f} GiB", flush=True)
        records.append({
            "split": split,
            "remote_file": remote_name,
            "local_file": relative(downloaded, repo),
            "size_bytes": size,
            "sha256": sha256_file(downloaded),
        })
    write_json(paths["root"] / "download_manifest.json", {
        "dataset_repo": DATASET_REPO,
        "expected_release": EXPECTED_VERSION,
        "archives": records,
    })
    print("Download complete. Submit: sbatch stage7_textflux.slurm", flush=True)


def safe_member_target(destination: Path, member_name: str) -> Path:
    pure = PurePosixPath(member_name)
    if pure.is_absolute() or ".." in pure.parts:
        raise RuntimeError(f"Unsafe archive path: {member_name}")
    target = destination.joinpath(*pure.parts).resolve()
    destination_resolved = destination.resolve()
    if target != destination_resolved and destination_resolved not in target.parents:
        raise RuntimeError(f"Archive member escapes extraction folder: {member_name}")
    return target


def extract_one(archive: Path, destination: Path) -> None:
    archive_hash = sha256_file(archive)
    marker = destination / ".stage7_extract_complete.json"
    if marker.is_file():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous.get("archive_sha256") == archive_hash:
            print("SKIP extraction; verified marker:", destination, flush=True)
            return
        raise RuntimeError(f"Extraction marker does not match the archive: {destination}")
    if destination.exists() and any(destination.iterdir()):
        raise RuntimeError(
            f"Incomplete extraction folder exists: {destination}. Move it aside, then rerun extract."
        )
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    print("EXTRACT", archive, "->", destination, flush=True)
    with tarfile.open(archive, mode="r:xz") as bundle:
        for member in bundle:
            target = safe_member_target(destination, member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                source = bundle.extractfile(member)
                if source is None:
                    raise RuntimeError(f"Cannot read archive member: {member.name}")
                temporary = target.with_name(target.name + ".partial")
                with source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
                os.replace(temporary, target)
            else:
                raise RuntimeError(
                    f"Archive contains unsupported link/device member: {member.name}"
                )
            count += 1
            if count % 1000 == 0:
                print(f"  extracted {count} entries", flush=True)
    write_json(marker, {
        "archive": archive.name,
        "archive_sha256": archive_hash,
        "entries": count,
    })
    print(f"Extraction complete: {count} entries", flush=True)


def extract_archives(repo: Path) -> None:
    paths = stage_paths(repo)
    for split, remote_name in ARCHIVES.items():
        archive = archive_path(paths["raw"], remote_name)
        if not archive.is_file():
            raise FileNotFoundError(
                f"Missing {archive}. First run: python stage7_textflux.py download"
            )
        extract_one(archive, paths["extracted"] / split)


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def role_for_image(path: Path) -> str:
    parts = {part.lower() for part in path.parts}
    if "i_s" in parts:
        return "source_crop"
    if "t_f" in parts:
        return "target_crop"
    if "i_full" in parts:
        return "full_scene"
    if "mask_s" in parts or "mask_t" in parts:
        return "mask"
    return "other"


def inspect_image(item: tuple[str, Path, Path]) -> dict:
    split, path, repo = item
    record = {
        "official_split": split,
        "path": relative(path, repo),
        "role": role_for_image(path),
        "bytes": path.stat().st_size,
        "width": "",
        "height": "",
        "mode": "",
        "sha256": "",
        "valid": "no",
        "error": "",
    }
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            record.update(width=image.width, height=image.height, mode=image.mode)
        record["sha256"] = sha256_file(path)
        record["valid"] = "yes"
    except Exception as exc:  # the error is recorded in validation_issues.csv
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def parse_label_line(line: str) -> tuple[str, str] | None:
    value = line.strip().lstrip("\ufeff")
    if not value or value.startswith("#"):
        return None
    if value.startswith("{"):
        try:
            obj = json.loads(value)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            name = obj.get("file_name") or obj.get("filename") or obj.get("image")
            text = obj.get("text") or obj.get("label") or obj.get("target")
            if name is not None and text is not None:
                return str(name).strip(), str(text).strip()
    if "\t" in value:
        name, payload = value.split("\t", 1)
        return name.strip().strip('"'), payload.strip().strip('"')
    try:
        parsed = next(csv.reader([value]))
    except csv.Error:
        parsed = []
    if len(parsed) >= 2 and (Path(parsed[0].strip()).suffix.lower() in IMAGE_SUFFIXES):
        return parsed[0].strip(), parsed[1].strip()
    parts = value.split(maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip().strip('"'), parts[1].strip().strip('"')
    return None


def load_labels(path: Path | None) -> tuple[dict[str, str], list[dict]]:
    mapping: dict[str, str] = {}
    raw_rows: list[dict] = []
    if path is None or not path.is_file():
        return mapping, raw_rows
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    for line_number, line in enumerate(text.splitlines(), start=1):
        parsed = parse_label_line(line)
        raw_rows.append({
            "label_file": str(path),
            "line_number": line_number,
            "parsed": "yes" if parsed else "no",
            "raw_line": line,
        })
        if parsed:
            name, label = parsed
            mapping[name] = label
            mapping.setdefault(Path(name).name, label)
            mapping.setdefault(Path(name).stem, label)
    return mapping, raw_rows


def label_for(path: Path, mapping: dict[str, str]) -> str:
    return mapping.get(path.name, mapping.get(path.stem, ""))


def sibling_file(directory: Path, filename: str) -> Path | None:
    direct = directory / filename
    if direct.is_file():
        return direct
    matches = sorted(p for p in directory.glob("*.txt") if p.name.lower() == filename.lower())
    return matches[0] if matches else None


def image_by_stem(directory: Path | None, stem: str, exact_name: str = "") -> Path | None:
    if directory is None or not directory.is_dir():
        return None
    if exact_name:
        exact = directory / exact_name
        if is_image(exact):
            return exact
    matches = sorted(p for p in directory.iterdir() if is_image(p) and p.stem == stem)
    return matches[0] if len(matches) == 1 else None


def find_full_scene(group: Path, source: Path) -> Path | None:
    full_dir = group / "i_full"
    same = image_by_stem(full_dir, source.stem, source.name)
    if same:
        return same
    full_label = sibling_file(group, "i_s_full.txt")
    if full_label and full_dir.is_dir():
        for line in full_label.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            if source.name not in line and source.stem not in line:
                continue
            candidates = re.findall(r"[^\s,;]+\.(?:png|jpe?g|webp|bmp|tiff?)", line,
                                    flags=re.IGNORECASE)
            for candidate in reversed(candidates):
                possible = full_dir / Path(candidate).name
                if possible.is_file():
                    return possible
    return None


def arabic_character(char: str) -> bool:
    code = ord(char)
    return (
        0x0600 <= code <= 0x06FF
        or 0x0750 <= code <= 0x077F
        or 0x08A0 <= code <= 0x08FF
        or 0xFB50 <= code <= 0xFDFF
        or 0xFE70 <= code <= 0xFEFF
    )


def structural_metadata(text: str) -> dict[str, str]:
    normalized = unicodedata.normalize("NFC", text)
    letters_only = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    has_arabic = any(arabic_character(ch) and unicodedata.category(ch).startswith("L")
                     for ch in normalized)
    has_marks = any(arabic_character(ch) and unicodedata.combining(ch) for ch in normalized)
    has_lam_alef = any(pair in letters_only for pair in ("لا", "لأ", "لإ", "لآ"))
    dot_letters = set("بتثجخزذشضظغفقنيئةىيپچژگڤ")
    nonjoining = set("اأإآدذرزژوؤءةى")
    has_dots = any(ch in dot_letters for ch in letters_only)
    has_digits = any(ch.isdigit() for ch in normalized)
    has_latin = any("LATIN" in unicodedata.name(ch, "") for ch in normalized)
    has_nonjoining = any(ch in nonjoining for ch in letters_only)
    tags = []
    if has_marks:
        tags.append("diacritics")
    if has_lam_alef:
        tags.append("lam_alef")
    if has_dots:
        tags.append("dot_letters")
    if has_nonjoining:
        tags.append("nonjoining_letters")
    if has_digits or has_latin:
        tags.append("mixed_direction")
    if sum(1 for ch in letters_only if arabic_character(ch)) >= 7:
        tags.append("long_word")
    if not tags:
        tags.append("other")
    return {
        "target_nfc": normalized,
        "contains_arabic": "yes" if has_arabic else "no",
        "has_diacritics": "yes" if has_marks else "no",
        "has_lam_alef": "yes" if has_lam_alef else "no",
        "has_dot_letters": "yes" if has_dots else "no",
        "has_digits": "yes" if has_digits else "no",
        "has_mixed_latin": "yes" if (has_arabic and has_latin) else "no",
        "has_nonjoining_letter": "yes" if has_nonjoining else "no",
        "structural_tags": ";".join(tags),
    }


def group_dirs(split_root: Path) -> list[Path]:
    return sorted({path.parent for path in split_root.rglob("*")
                   if path.is_dir() and path.name.lower() == "i_s"})


def build_pairs(
    repo: Path,
    split: str,
    split_root: Path,
    inventory_by_path: dict[str, dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    rows: list[dict] = []
    issues: list[dict] = []
    raw_labels: list[dict] = []
    for group in group_dirs(split_root):
        source_dir = group / "i_s"
        target_dir = group / "t_f"
        source_map, raw = load_labels(sibling_file(group, "i_s.txt"))
        raw_labels.extend(raw)
        target_map, raw = load_labels(sibling_file(group, "i_t.txt"))
        raw_labels.extend(raw)
        group_id = relative(group, split_root)
        for source in sorted(p for p in source_dir.iterdir() if is_image(p)):
            target = image_by_stem(target_dir, source.stem, source.name)
            full = find_full_scene(group, source)
            pair_key = f"{split}/{group_id}/{source.name}"
            pair_id = f"{split}_{hashlib.sha1(pair_key.encode('utf-8')).hexdigest()[:16]}"
            source_rel = relative(source, repo)
            target_rel = relative(target, repo) if target else ""
            full_rel = relative(full, repo) if full else ""
            source_info = inventory_by_path.get(source_rel, {})
            target_info = inventory_by_path.get(target_rel, {}) if target else {}
            target_text = label_for(target or source, target_map)
            source_text = label_for(source, source_map)
            row = {
                "pair_id": pair_id,
                "official_split": split,
                "research_split": "test" if split == "eval" else "",
                "group_id": group_id,
                "source_crop": source_rel,
                "target_crop": target_rel,
                "full_scene": full_rel,
                "source_text": source_text,
                "target_text": target_text,
                "source_width": source_info.get("width", ""),
                "source_height": source_info.get("height", ""),
                "target_width": target_info.get("width", ""),
                "target_height": target_info.get("height", ""),
                "source_sha256": source_info.get("sha256", ""),
                "target_sha256": target_info.get("sha256", ""),
            }
            row.update(structural_metadata(target_text))
            rows.append(row)
            if target is None:
                issues.append({"severity": "error", "pair_id": pair_id,
                               "issue": "missing_target_crop", "detail": str(target_dir)})
            if not target_text:
                issues.append({"severity": "error", "pair_id": pair_id,
                               "issue": "missing_target_text", "detail": str(group)})
            elif row["contains_arabic"] != "yes":
                issues.append({"severity": "warning", "pair_id": pair_id,
                               "issue": "target_has_no_arabic_letter", "detail": target_text})
    return rows, issues, raw_labels


def pair_binary_key(row: dict) -> tuple[str, str] | None:
    """Return a content identity for a source/target crop pair.

    The main STIPLAR language archive contains both the training and evaluation
    folders, while STIPLAR-eval republishes the evaluation pairs with new
    numbering.  Filenames therefore cannot be used to identify the overlap,
    but the crop bytes can.
    """
    source_hash = str(row.get("source_sha256", "")).strip()
    target_hash = str(row.get("target_sha256", "")).strip()
    if not source_hash or not target_hash:
        return None
    return source_hash, target_hash


def normalize_official_pairs(
    rows: list[dict],
) -> tuple[list[dict], dict, list[dict]]:
    """Remove the evaluation copies bundled inside the main language archive.

    STIPLAR-ar.tar.xz exposes all 6,316 Arabic pairs (5,335 train + 981 eval).
    STIPLAR-ar-eval.tar.xz contains the same 981 evaluation pairs in the
    official evaluation layout.  We retain the latter as the only test copy.
    No file is deleted or modified; this function changes manifests only.
    """
    raw_counts = {
        split: sum(row.get("official_split") == split for row in rows)
        for split in ARCHIVES
    }
    details = {
        "raw_archive_pairs": raw_counts,
        "embedded_eval_pairs_removed": 0,
        "normalization_method": "not_needed",
        "unmatched_eval_pairs": 0,
    }
    issues: list[dict] = []

    # Some archive revisions may already contain training-only data.
    if raw_counts == EXPECTED_PAIRS:
        return rows, details, issues

    expected_combined = EXPECTED_PAIRS["train"] + EXPECTED_PAIRS["eval"]
    bundled_layout = (
        raw_counts["train"] == expected_combined
        and raw_counts["eval"] == EXPECTED_PAIRS["eval"]
    )
    if not bundled_layout:
        return rows, details, issues

    # Use a multimap because two legitimate pairs can occasionally contain
    # identical crop bytes.  Pop exactly one main-archive row per eval row.
    main_by_content: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        if row.get("official_split") != "train":
            continue
        key = pair_binary_key(row)
        if key is not None:
            main_by_content.setdefault(key, []).append(row)
    for candidates in main_by_content.values():
        candidates.sort(key=lambda item: item["pair_id"], reverse=True)

    remove_pair_ids: set[str] = set()
    unmatched: list[str] = []
    eval_rows = sorted(
        (row for row in rows if row.get("official_split") == "eval"),
        key=lambda item: item["pair_id"],
    )
    for eval_row in eval_rows:
        key = pair_binary_key(eval_row)
        candidates = main_by_content.get(key, []) if key is not None else []
        if not candidates:
            unmatched.append(eval_row["pair_id"])
            continue
        remove_pair_ids.add(candidates.pop()["pair_id"])

    details["unmatched_eval_pairs"] = len(unmatched)
    if unmatched or len(remove_pair_ids) != EXPECTED_PAIRS["eval"]:
        details["normalization_method"] = "content_hash_match_failed"
        issues.append({
            "severity": "error",
            "pair_id": "",
            "issue": "embedded_eval_normalization_failed",
            "detail": (
                f"The main archive contains {raw_counts['train']} pairs, but only "
                f"{len(remove_pair_ids)} of {raw_counts['eval']} official evaluation "
                "pairs could be matched by source+target SHA-256. Do not create a "
                "train/test split until the archive layout is inspected."
            ),
        })
        return rows, details, issues

    normalized = [row for row in rows if row["pair_id"] not in remove_pair_ids]
    details["embedded_eval_pairs_removed"] = len(remove_pair_ids)
    details["normalization_method"] = "source_target_sha256"
    return normalized, details, issues


def assign_research_splits(rows: list[dict]) -> None:
    for row in rows:
        if row["official_split"] == "eval":
            row["research_split"] = "test"
            continue
        # Keep crops from a known full scene together. If STIPLAR does not
        # expose the full-scene mapping for a pair, fall back to that pair's
        # stable ID instead of assigning an entire provenance folder at once.
        group_key = row["full_scene"] or row["pair_id"]
        bucket = int(stable_hash(group_key)[:8], 16) % 100
        row["research_split"] = "validation" if bucket < VALIDATION_PERCENT else "train"


def primary_category(row: dict) -> str:
    tags = set(filter(None, row.get("structural_tags", "").split(";")))
    for tag in ("diacritics", "mixed_direction", "lam_alef", "dot_letters",
                "nonjoining_letters", "long_word", "other"):
        if tag in tags:
            return tag
    return "other"


def balanced_sample(rows: list[dict], size: int) -> list[dict]:
    buckets: dict[str, list[dict]] = {}
    for row in rows:
        buckets.setdefault(primary_category(row), []).append(row)
    for category in buckets:
        buckets[category].sort(key=lambda row: stable_hash(row["pair_id"]))
    chosen: list[dict] = []
    categories = sorted(buckets)
    while len(chosen) < min(size, len(rows)):
        changed = False
        for category in categories:
            if buckets[category]:
                chosen.append(buckets[category].pop(0))
                changed = True
                if len(chosen) == min(size, len(rows)):
                    break
        if not changed:
            break
    return chosen


def fit_image(path: Path, width: int, height: int) -> Image.Image:
    panel = Image.new("RGB", (width, height), "#eeeeee")
    with Image.open(path) as image:
        copy = image.convert("RGB")
    copy.thumbnail((width - 12, height - 12), Image.Resampling.LANCZOS)
    panel.paste(copy, ((width - copy.width) // 2, (height - copy.height) // 2))
    return panel


def load_sheet_fonts(repo: Path) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont,
                                           ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    arabic_font = repo / "resource/font/Arial-Unicode-Regular.ttf"
    try:
        regular = ImageFont.truetype(str(arabic_font), 19)
        small = ImageFont.truetype(str(arabic_font), 14)
    except OSError:
        try:
            regular = ImageFont.truetype("DejaVuSans.ttf", 19)
            small = ImageFont.truetype("DejaVuSans.ttf", 14)
        except OSError:
            regular = small = ImageFont.load_default()
    return regular, small


def make_contact_sheets(repo: Path, rows: list[dict], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    page_size = 12
    regular, small = load_sheet_fonts(repo)
    panel_w, panel_h = 315, 150
    margin, gap, title_h = 18, 14, 76
    card_w = 2 * panel_w + gap
    card_h = panel_h + 84
    for page_number, start in enumerate(range(0, len(rows), page_size), start=1):
        page_rows = rows[start:start + page_size]
        width = card_w + 2 * margin
        height = title_h + len(page_rows) * (card_h + gap) + margin
        board = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(board)
        draw.text((margin, 12), f"Stage 7 STIPLAR Arabic review — page {page_number}",
                  fill="black", font=regular)
        draw.text((margin, 42), "Left: source crop. Right: paired target reference.",
                  fill="#333333", font=small)
        for index, row in enumerate(page_rows):
            x = margin
            y = title_h + index * (card_h + gap)
            draw.rectangle((x, y, x + card_w, y + card_h), outline="#aaaaaa", width=2)
            draw.text((x + 8, y + 7), row["pair_id"], fill="#222222", font=small)
            target = row["target_text"] or "[missing target label]"
            try:
                draw.text((x + card_w - 10, y + 29), target, anchor="ra", direction="rtl",
                          language="ar", fill="#111111", font=regular)
            except (TypeError, KeyError):
                draw.text((x + 8, y + 29), target, fill="#111111", font=regular)
            source_path = Path(row["source_crop"])
            target_path = Path(row["target_crop"]) if row["target_crop"] else None
            if not source_path.is_absolute():
                source_path = repo / source_path
            if target_path is not None and not target_path.is_absolute():
                target_path = repo / target_path
            image_y = y + 70
            if source_path.is_file():
                board.paste(fit_image(source_path, panel_w, panel_h), (x, image_y))
            if target_path is not None and target_path.is_file():
                board.paste(fit_image(target_path, panel_w, panel_h),
                            (x + panel_w + gap, image_y))
        board.save(output / f"review_{page_number:03d}.png")


def prepare_review(prepared: Path, repo: Path, test_rows: list[dict]) -> list[dict]:
    review_sample = balanced_sample(test_rows, REVIEW_SIZE)
    review_path = prepared / "review.csv"
    previous: dict[str, dict] = {}
    if review_path.is_file():
        with review_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("pair_id"):
                    previous[row["pair_id"]] = row
    review_rows = []
    for row in review_sample:
        old = previous.get(row["pair_id"], {})
        review_rows.append({
            "pair_id": row["pair_id"],
            "target_text": row["target_text"],
            "source_crop": row["source_crop"],
            "target_crop": row["target_crop"],
            "label_correct_yes_no": old.get("label_correct_yes_no", ""),
            "pair_style_matched_yes_no": old.get("pair_style_matched_yes_no", ""),
            "image_quality_ok_yes_no": old.get("image_quality_ok_yes_no", ""),
            "notes": old.get("notes", ""),
        })
    write_csv(review_path, REVIEW_FIELDS, review_rows)
    make_contact_sheets(repo, review_rows, prepared / "contact_sheets")
    return review_rows


def duplicate_rows(inventory: list[dict], active_paths: set[str]) -> list[dict]:
    """List repeated individual semantic images referenced by active pairs.

    A repeated individual crop is not automatically a repeated *pair*.
    STIPLAR can reuse one crop/full-scene asset in more than one pair, so these
    rows are diagnostic.  Exact source+target pair overlap is checked
    separately by exact_pair_duplicate_rows().
    """
    groups: dict[str, list[dict]] = {}
    for row in inventory:
        # Repeated binary masks and auxiliary renders are normal and are not
        # evidence of train/test leakage.  Also ignore the intentionally
        # repeated eval files in the main archive after manifest normalization.
        # Check only semantic images referenced by an active train/eval pair.
        if (row["valid"] == "yes" and row["sha256"]
                and row["path"] in active_paths
                and row["role"] in {"source_crop", "target_crop", "full_scene"}):
            groups.setdefault(row["sha256"], []).append(row)
    output = []
    for digest, rows in groups.items():
        if len(rows) < 2:
            continue
        splits = sorted({row["official_split"] for row in rows})
        output.append({
            "sha256": digest,
            "count": len(rows),
            "cross_split": "yes" if len(splits) > 1 else "no",
            "splits": ";".join(splits),
            "roles": ";".join(sorted({row["role"] for row in rows})),
            "paths": ";".join(row["path"] for row in rows),
        })
    return sorted(output, key=lambda row: (row["cross_split"] != "yes", row["sha256"]))


def exact_pair_duplicate_rows(pairs: list[dict]) -> list[dict]:
    """Return exact source+target image pairs occurring in multiple splits.

    This is the leakage condition that must block the dataset lock.  Sharing
    only one constituent image is retained as a documented warning so that the
    official STIPLAR evaluation protocol remains reproducible.
    """
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in pairs:
        key = pair_binary_key(row)
        if key is not None:
            groups.setdefault(key, []).append(row)

    output: list[dict] = []
    for (source_hash, target_hash), rows in groups.items():
        splits = sorted({row["official_split"] for row in rows})
        if len(splits) < 2:
            continue
        output.append({
            "source_sha256": source_hash,
            "target_sha256": target_hash,
            "count": len(rows),
            "splits": ";".join(splits),
            "pair_ids": ";".join(sorted(row["pair_id"] for row in rows)),
            "source_paths": ";".join(sorted({row["source_crop"] for row in rows})),
            "target_paths": ";".join(sorted({row["target_crop"] for row in rows})),
        })
    return sorted(output, key=lambda row: (row["source_sha256"], row["target_sha256"]))


def prepare_dataset(repo: Path, refresh_lock: bool = False) -> dict:
    paths = stage_paths(repo)
    extracted = paths["extracted"]
    prepared = paths["prepared"]
    prepared.mkdir(parents=True, exist_ok=True)
    split_roots = {split: extracted / split for split in ARCHIVES}
    missing = [str(root) for root in split_roots.values() if not root.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Stage 7 archives have not been extracted:\n" + "\n".join(missing)
            + "\nRun: python stage7_textflux.py extract"
        )

    image_items = []
    for split, root in split_roots.items():
        image_items.extend((split, path, repo) for path in root.rglob("*") if is_image(path))
    if not image_items:
        raise RuntimeError("No images were found in the extracted STIPLAR Arabic folders.")
    workers = min(8, max(1, os.cpu_count() or 1))
    print(f"Inspecting {len(image_items)} images with {workers} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        inventory = list(pool.map(inspect_image, image_items))
    inventory.sort(key=lambda row: (row["official_split"], row["path"]))
    inventory_fields = (
        "official_split", "path", "role", "bytes", "width", "height", "mode",
        "sha256", "valid", "error",
    )
    write_csv(prepared / "image_inventory.csv", inventory_fields, inventory)
    inventory_by_path = {row["path"]: row for row in inventory}

    pairs: list[dict] = []
    issues: list[dict] = []
    raw_labels: list[dict] = []
    for split, root in split_roots.items():
        split_pairs, split_issues, split_labels = build_pairs(
            repo, split, root, inventory_by_path
        )
        pairs.extend(split_pairs)
        issues.extend(split_issues)
        raw_labels.extend(split_labels)
    pairs, archive_normalization, normalization_issues = normalize_official_pairs(pairs)
    issues.extend(normalization_issues)
    assign_research_splits(pairs)
    pairs.sort(key=lambda row: (row["research_split"], row["pair_id"]))

    for item in inventory:
        if item["valid"] != "yes":
            issues.append({"severity": "error", "pair_id": "",
                           "issue": "corrupt_image", "detail": item["path"] + ": " + item["error"]})
    active_paths = {
        path
        for row in pairs
        for path in (row.get("source_crop", ""), row.get("target_crop", ""),
                     row.get("full_scene", ""))
        if path
    }
    duplicates = duplicate_rows(inventory, active_paths)
    exact_pair_duplicates = exact_pair_duplicate_rows(pairs)

    # Reuse of one image asset is useful audit information but is not the same
    # as putting an identical source+target training example into the test set.
    # Preserve the official STIPLAR split and report such asset reuse as a
    # warning.  An exact cross-split pair remains a blocking error.
    for row in duplicates:
        if row["cross_split"] == "yes":
            issues.append({
                "severity": "warning",
                "pair_id": "",
                "issue": "cross_split_shared_image",
                "detail": (
                    f"roles={row['roles']}; paths={row['paths']}. "
                    "This is an individual shared asset, not an exact pair overlap."
                ),
            })
    for row in exact_pair_duplicates:
        issues.append({
            "severity": "error",
            "pair_id": "",
            "issue": "cross_split_duplicate_pair",
            "detail": row["pair_ids"],
        })

    count_by_official = {
        split: sum(row["official_split"] == split for row in pairs) for split in ARCHIVES
    }
    count_by_research = {
        split: sum(row["research_split"] == split for row in pairs)
        for split in ("train", "validation", "test")
    }
    for split, expected in EXPECTED_PAIRS.items():
        if count_by_official[split] != expected:
            issues.append({
                "severity": "error", "pair_id": "", "issue": "official_pair_count_mismatch",
                "detail": f"{split}: found {count_by_official[split]}, expected {expected}",
            })

    label_fields = ("label_file", "line_number", "parsed", "raw_line")
    write_csv(prepared / "labels_raw.csv", label_fields, raw_labels)
    write_csv(prepared / "pairs_all.csv", PAIR_FIELDS, pairs)
    for split in ("train", "validation", "test"):
        write_csv(prepared / f"{split}_manifest.csv", PAIR_FIELDS,
                  (row for row in pairs if row["research_split"] == split))
    test_rows = [row for row in pairs if row["research_split"] == "test"]
    core_rows = balanced_sample(test_rows, CORE_TEST_SIZE)
    write_csv(prepared / "test_core_200.csv", PAIR_FIELDS, core_rows)
    write_csv(prepared / "duplicates.csv",
              ("sha256", "count", "cross_split", "splits", "roles", "paths"),
              duplicates)
    write_csv(
        prepared / "pair_duplicates.csv",
        ("source_sha256", "target_sha256", "count", "splits", "pair_ids",
         "source_paths", "target_paths"),
        exact_pair_duplicates,
    )
    write_csv(prepared / "validation_issues.csv",
              ("severity", "pair_id", "issue", "detail"), issues)
    review_rows = prepare_review(prepared, repo, test_rows)

    error_count = sum(row["severity"] == "error" for row in issues)
    warning_count = sum(row["severity"] == "warning" for row in issues)
    summary = {
        "stage": 7,
        "dataset": "STIPLAR Arabic",
        "source_repository": DATASET_REPO,
        "expected_release": EXPECTED_VERSION,
        "expected_official_pairs": EXPECTED_PAIRS,
        "raw_archive_pairs": archive_normalization["raw_archive_pairs"],
        "embedded_eval_pairs_removed": archive_normalization[
            "embedded_eval_pairs_removed"
        ],
        "archive_normalization_method": archive_normalization[
            "normalization_method"
        ],
        "unmatched_eval_pairs": archive_normalization["unmatched_eval_pairs"],
        "found_official_pairs": count_by_official,
        "research_split_pairs": count_by_research,
        "images": len(inventory),
        "corrupt_images": sum(row["valid"] != "yes" for row in inventory),
        "duplicate_groups": len(duplicates),
        "cross_split_shared_image_groups": sum(
            row["cross_split"] == "yes" for row in duplicates
        ),
        "cross_split_exact_pair_groups": len(exact_pair_duplicates),
        # Retained for compatibility with an earlier Stage 7 summary.  This
        # value counts shared individual images, not exact duplicated pairs.
        "cross_split_duplicate_groups": sum(row["cross_split"] == "yes" for row in duplicates),
        "errors": error_count,
        "warnings": warning_count,
        "core_test_size": len(core_rows),
        "manual_review_size": len(review_rows),
        "split_seed": SPLIT_SEED,
        "ready_to_lock": error_count == 0,
    }
    write_json(prepared / "audit_summary.json", summary)

    fingerprint_material = []
    for row in sorted(pairs, key=lambda item: item["pair_id"]):
        fingerprint_material.append("\t".join((
            row["pair_id"], row["research_split"], row["source_sha256"],
            row["target_sha256"], unicodedata.normalize("NFC", row["target_text"]),
        )))
    fingerprint = hashlib.sha256("\n".join(fingerprint_material).encode("utf-8")).hexdigest()
    lock_value = {
        "schema": "textflux-arabic-stage7-lock-v3",
        "dataset": "STIPLAR Arabic",
        "source_repository": DATASET_REPO,
        "expected_release": EXPECTED_VERSION,
        "fingerprint_sha256": fingerprint,
        "official_pair_counts": count_by_official,
        "research_split_counts": count_by_research,
        "split_seed": SPLIT_SEED,
        "validation_percent": VALIDATION_PERCENT,
        "core_test_size": len(core_rows),
        "cross_split_shared_image_groups": summary["cross_split_shared_image_groups"],
        "cross_split_exact_pair_groups": summary["cross_split_exact_pair_groups"],
    }
    lock_path = prepared / "dataset_lock.json"
    if error_count == 0:
        if lock_path.is_file():
            old = json.loads(lock_path.read_text(encoding="utf-8"))
            if old != lock_value and not refresh_lock:
                raise RuntimeError(
                    f"Dataset differs from the existing lock: {lock_path}. "
                    "Investigate the change; use --refresh-lock only after approving it."
                )
        write_json(lock_path, lock_value)
    elif lock_path.is_file():
        raise RuntimeError(
            "The current dataset audit contains errors but an older dataset lock exists. "
            "Do not continue until validation_issues.csv is resolved."
        )

    card = f"""# Stage 7 Arabic experiment dataset

- Source: `{DATASET_REPO}`
- Release expected: {EXPECTED_VERSION}
- Raw main-archive pairs discovered: {archive_normalization['raw_archive_pairs']['train']}
- Evaluation copies removed from main archive: {archive_normalization['embedded_eval_pairs_removed']}
- Official train pairs: {count_by_official['train']} (expected {EXPECTED_PAIRS['train']})
- Official evaluation pairs: {count_by_official['eval']} (expected {EXPECTED_PAIRS['eval']})
- Research training pairs: {count_by_research['train']}
- Research validation pairs: {count_by_research['validation']}
- Locked test pairs: {count_by_research['test']}
- Core ablation test: {len(core_rows)} pairs
- Split method: deterministic, grouped by full scene when available
- Audit errors: {error_count}; warnings: {warning_count}
- Exact train/evaluation pair overlaps: {len(exact_pair_duplicates)}
- Shared individual image groups across the official split: {summary['cross_split_shared_image_groups']}

The official STIPLAR evaluation partition is never used for training or model
selection.  `test_core_200.csv` is a deterministic subset for repeated ablation
runs; final reporting should also use the complete `test_manifest.csv`.

An individual crop or full-scene image reused by different official pairs is
recorded as a warning in `validation_issues.csv`.  Only an identical
source+target pair across training and evaluation is treated as blocking
leakage.  This distinction preserves STIPLAR's official pair-level protocol.
"""
    atomic_text(prepared / "DATASET_CARD.md", card)

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if error_count:
        print("NOT LOCKED: inspect", prepared / "validation_issues.csv", flush=True)
    else:
        print("Dataset locked:", lock_path, flush=True)
        print("Inspect contact sheets and fill:", prepared / "review.csv", flush=True)
        print("Then run: python stage7_textflux.py report", flush=True)
    return summary


def report(repo: Path) -> None:
    prepared = stage_paths(repo)["prepared"]
    summary_path = prepared / "audit_summary.json"
    lock_path = prepared / "dataset_lock.json"
    review_path = prepared / "review.csv"
    if not summary_path.is_file() or not review_path.is_file():
        raise FileNotFoundError("Run Stage 7 prepare before report.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with review_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != REVIEW_FIELDS:
            raise ValueError(f"Keep review.csv columns exactly as created: {REVIEW_FIELDS}")
        rows = list(reader)
    if len(rows) != summary["manual_review_size"]:
        raise ValueError(
            f"review.csv must retain all {summary['manual_review_size']} Stage 7 rows."
        )
    decision_fields = (
        "label_correct_yes_no", "pair_style_matched_yes_no", "image_quality_ok_yes_no"
    )
    invalid = []
    incomplete = []
    negative = []
    for row in rows:
        for field in decision_fields:
            value = row[field].strip().lower()
            if value not in ("", "yes", "no"):
                invalid.append(f"{row['pair_id']}:{field}={value}")
            elif not value:
                incomplete.append(f"{row['pair_id']}:{field}")
            elif value == "no":
                negative.append(f"{row['pair_id']}:{field}")
    if invalid:
        raise ValueError("Use only yes, no, or blank in review fields: " + ", ".join(invalid[:10]))

    lines = [
        "Stage 7 TextFlux Arabic dataset preparation",
        f"Dataset: STIPLAR Arabic; expected release: {summary['expected_release']}",
        f"Archive normalization: removed "
        f"{summary.get('embedded_eval_pairs_removed', 0)} repeated evaluation pairs "
        "from the main archive",
        f"Official pairs: train={summary['found_official_pairs']['train']}; "
        f"evaluation={summary['found_official_pairs']['eval']}",
        f"Research split: train={summary['research_split_pairs']['train']}; "
        f"validation={summary['research_split_pairs']['validation']}; "
        f"test={summary['research_split_pairs']['test']}",
        f"Audit: errors={summary['errors']}; warnings={summary['warnings']}; "
        f"exact cross-split pair overlaps="
        f"{summary.get('cross_split_exact_pair_groups', 0)}; "
        f"shared-image groups="
        f"{summary.get('cross_split_shared_image_groups', summary.get('cross_split_duplicate_groups', 0))}",
        f"Manual quality-control sample: {len(rows)} pairs",
        "",
    ]
    if not summary.get("ready_to_lock") or not lock_path.is_file():
        lines.append("FAIL: the dataset did not pass the automatic audit and is not locked.")
    elif incomplete:
        lines.append(
            f"INCOMPLETE: {len(incomplete)} review answers are blank. Fill review.csv and rerun report."
        )
    elif negative:
        lines.append(
            f"HOLD: {len(negative)} review checks are marked no. Inspect those pairs before Stage 8."
        )
        lines.extend("  " + item for item in negative[:20])
    else:
        lines.append(
            "PASS: the Arabic dataset, official test partition, deterministic validation split, "
            "and manual quality-control sample are locked. Proceed to Stage 8: unchanged "
            "TextFlux Arabic baseline inference."
        )
    lines.append(
        "Stage 7 prepares data only; it does not claim an Arabic model improvement."
    )
    output = prepared / "stage7_summary.txt"
    atomic_text(output, "\n".join(lines) + "\n")
    print("\n".join(lines))
    print("Saved:", output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", nargs="?", default="status",
        choices=("status", "download", "extract", "prepare", "report", "all"),
    )
    parser.add_argument(
        "--refresh-lock", action="store_true",
        help="Replace an existing dataset lock only after deliberately approving a data change.",
    )
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent
    os.chdir(repo)
    if args.action == "status":
        print_status(repo)
    elif args.action == "download":
        download_archives(repo)
    elif args.action == "extract":
        extract_archives(repo)
    elif args.action == "prepare":
        prepare_dataset(repo, refresh_lock=args.refresh_lock)
    elif args.action == "report":
        report(repo)
    else:
        download_archives(repo)
        extract_archives(repo)
        prepare_dataset(repo, refresh_lock=args.refresh_lock)


if __name__ == "__main__":
    main()