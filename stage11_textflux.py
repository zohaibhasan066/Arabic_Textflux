#!/usr/bin/env python3
"""Stage 11: fast blinded human validation of Stage 8 vs Stage 9 Arabic outputs.

This stage does not train a model, generate images, or run OCR.  It creates a
portable browser review bundle from saved Stage 8/9 images and later unblinds
the completed CSV to produce a compact human-evaluation report.

Typical use
-----------
    python stage11_textflux.py prepare
    # Open stage11_human_evaluation_full_scene/stage11_review_bundle.zip locally,
    # complete blind_review.html, and copy the downloaded CSV back as:
    # stage11_human_evaluation_full_scene/stage11_review.csv
    python stage11_textflux.py report

The primary estimate uses a deterministic simple-random sample of 50 pairs.
Ten additional difficult examples are diagnostic only and are never mixed into
the primary accuracy estimate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
import random
import shutil
import sys
import traceback
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


VERSION = "textflux-stage11-human-review-v2-full-scene"
DEFAULT_OUTPUT = Path("stage11_human_evaluation_full_scene")
DEFAULT_PAIRWISE = Path("stage10_arabic_analysis/tables/pairwise_comparison.csv")
DEFAULT_BASELINE = Path("stage8_arabic_baseline_context")
DEFAULT_ADAPTED = Path("stage9_arabic_lora/test_evaluation")
DEFAULT_SEED = 20261103
PRIMARY_SIZE = 50
DIAGNOSTIC_SIZE = 10
CHOICES = ("a_only", "b_only", "both", "neither", "uncertain")
PREFERENCE_CHOICES = ("a", "b", "tie", "uncertain")
METRICS = ("exact", "readable", "dots", "joins")
REVIEW_COLUMNS = (
    "review_id", "pair_id", "subset", "target_text", "reviewer_id",
    "exact_choice", "readable_choice", "dots_choice", "joins_choice",
    "preference", "notes",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_key(seed: int, label: str, value: str) -> str:
    return hashlib.sha256(f"{seed}:{label}:{value}".encode("utf-8")).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def as_int(row: dict, key: str, default: int = 0) -> int:
    value = str(row.get(key, "")).strip().lower()
    if value in {"yes", "true"}:
        return 1
    if value in {"no", "false", ""}:
        return 0
    try:
        return int(float(value))
    except ValueError:
        return default


def as_float(row: dict, key: str, default: float = 0.0) -> float:
    try:
        value = float(str(row.get(key, "")).strip())
        return value if math.isfinite(value) else default
    except ValueError:
        return default


def resolve_existing(primary: Path, fallback: Path) -> Path:
    if primary.is_file():
        return primary.resolve()
    if fallback.is_file():
        return fallback.resolve()
    raise FileNotFoundError(f"Missing image. Tried: {primary} and {fallback}")


def validate_pairwise(rows: list[dict]) -> None:
    required = {
        "pair_id", "target_text", "cluster_id", "exact_transition",
        "baseline_image", "adapted_image", "adapted_cer",
        "adapted_exact_match", "adapted_no_detection", "has_diacritics",
        "target_characters", "structural_tags",
    }
    if not rows:
        raise ValueError("The Stage 10 pairwise CSV is empty")
    missing = sorted(required - set(rows[0]))
    if missing:
        raise ValueError("Stage 10 pairwise CSV is missing columns: " + ", ".join(missing))
    ids = [r["pair_id"].strip() for r in rows]
    if len(rows) != 200:
        raise ValueError(f"Expected the locked 200 Stage 10 pairs; found {len(rows)}")
    if len(set(ids)) != len(ids) or any(not x for x in ids):
        raise ValueError("Pair IDs are blank or duplicated")
    if any(not r.get("target_text", "").strip() for r in rows):
        raise ValueError("At least one target text is blank")


def choose_sample(rows: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    # The primary sample is selected before inspecting Stage 10 outcomes.
    ordered = sorted(rows, key=lambda r: stable_key(seed, "primary", r["pair_id"]))
    primary = ordered[:PRIMARY_SIZE]
    used = {r["pair_id"] for r in primary}

    def reason(row: dict) -> tuple[int, str]:
        if row.get("exact_transition") == "lost":
            return 0, "OCR exact regression"
        if as_int(row, "target_characters") >= 10:
            return 1, "long target (10+ codepoints)"
        if as_int(row, "has_diacritics") and not as_int(row, "adapted_exact_match"):
            return 2, "diacritic target not exact after adaptation"
        if as_int(row, "adapted_no_detection"):
            return 3, "no Arabic OCR detection after adaptation"
        return 4, "high adapted OCR character error"

    candidates = []
    for row in rows:
        if row["pair_id"] in used:
            continue
        tier, why = reason(row)
        candidates.append((tier, -as_float(row, "adapted_cer"),
                           stable_key(seed, "diagnostic", row["pair_id"]), why, row))
    candidates.sort(key=lambda item: item[:3])
    diagnostic = []
    for _, _, _, why, row in candidates[:DIAGNOSTIC_SIZE]:
        copy = dict(row)
        copy["diagnostic_reason"] = why
        diagnostic.append(copy)
    if len(primary) != PRIMARY_SIZE or len(diagnostic) != DIAGNOSTIC_SIZE:
        raise RuntimeError("Could not create the requested 50+10 review sample")
    return primary, diagnostic


def copy_if_changed(source: Path, destination: Path) -> str:
    source_hash = sha256(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.is_file() or sha256(destination) != source_hash:
        shutil.copy2(source, destination)
    return source_hash


def resolve_repo_path(repo: Path, value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else repo / path).resolve()


def integer_box(value, label: str, image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"Missing or invalid {label}")
    box = tuple(int(round(float(x))) for x in value)
    left, top, right, bottom = box
    if left < 0 or top < 0 or right > image_size[0] or bottom > image_size[1] or right <= left or bottom <= top:
        raise ValueError(f"{label} {box} is outside image size {image_size}")
    return box


def save_full_review_image(image, path: Path) -> str:
    """Save a full-resolution, high-quality browser image without cropping.

    The STIPLAR full scenes are JPEG files. Quality 96 with 4:4:4 chroma keeps
    the original dimensions and fine text while keeping the 180-image review
    bundle practical to download.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    image.convert("RGB").save(temporary, format="JPEG", quality=96,
                              subsampling=0, optimize=True)
    os.replace(temporary, path)
    return sha256(path)


def build_full_scene_assets(repo: Path, baseline_root: Path, adapted_root: Path,
                            row: dict, review_id: str, images_dir: Path) -> dict:
    """Reconstruct full-scene baseline/adapted images from saved context output.

    TextFlux generated only a bounded context to avoid changing unrelated scene
    pixels and to fit GPU memory.  We resize the saved generated context back to
    its original full-scene coordinates and composite it through the exact
    saved input mask. Pixels outside the mask remain the original full scene.
    """
    from PIL import Image, ImageDraw

    pair_id = row["pair_id"]
    baseline_input = baseline_root / "inputs" / pair_id
    adapted_input = adapted_root / "inputs" / pair_id
    baseline_meta = read_json(baseline_input / "input.json")
    adapted_meta = read_json(adapted_input / "input.json")
    geometry_keys = ("full_scene_manifest_path", "full_scene_sha256", "full_scene_size",
                     "context_bbox_full_scene", "context_content_bbox", "edit_bbox_full_scene")
    for key in geometry_keys:
        if baseline_meta.get(key) != adapted_meta.get(key):
            raise ValueError(f"{pair_id}: baseline/adapted full-scene geometry differs: {key}")

    scene_value = baseline_meta.get("full_scene_manifest_path") or row.get("full_scene", "")
    if not scene_value:
        raise ValueError(f"{pair_id}: missing full-scene path")
    full_scene_path = resolve_repo_path(repo, scene_value)
    if not full_scene_path.is_file():
        fallback = resolve_repo_path(repo, row.get("full_scene", ""))
        full_scene_path = fallback if fallback.is_file() else full_scene_path
    if not full_scene_path.is_file():
        raise FileNotFoundError(f"{pair_id}: full scene not found: {full_scene_path}")
    if baseline_meta.get("full_scene_sha256") and sha256(full_scene_path) != baseline_meta["full_scene_sha256"]:
        raise ValueError(f"{pair_id}: full-scene hash differs from the locked Stage 8 input")

    baseline_context = baseline_root / "outputs" / pair_id / "seed_42" / "generated_context.png"
    adapted_context = adapted_root / "outputs" / pair_id / "seed_42" / "generated_context.png"
    input_mask = baseline_input / "mask.png"
    for path in (baseline_context, adapted_context, input_mask):
        if not path.is_file():
            raise FileNotFoundError(f"{pair_id}: required full-scene reconstruction input is missing: {path}")

    # Stage 8 geometry was measured directly in encoded pixel coordinates, so
    # do not apply an EXIF rotation here.
    with Image.open(full_scene_path) as opened:
        original = opened.convert("RGB")
    expected_size = tuple(int(x) for x in baseline_meta.get("full_scene_size", []))
    if len(expected_size) != 2 or original.size != expected_size:
        raise ValueError(f"{pair_id}: full-scene size {original.size} differs from metadata {expected_size}")
    context_box = integer_box(baseline_meta.get("context_bbox_full_scene"),
                              "context_bbox_full_scene", original.size)
    edit_box = integer_box(baseline_meta.get("edit_bbox_full_scene"),
                           "edit_bbox_full_scene", original.size)
    content_box_raw = baseline_meta.get("context_content_bbox")
    if not isinstance(content_box_raw, list) or len(content_box_raw) != 4:
        raise ValueError(f"{pair_id}: invalid context_content_bbox")
    content_box = tuple(int(round(float(x))) for x in content_box_raw)
    with Image.open(input_mask) as opened:
        mask_canvas = opened.convert("L")
    if content_box[0] < 0 or content_box[1] < 0 or content_box[2] > mask_canvas.width or content_box[3] > mask_canvas.height:
        raise ValueError(f"{pair_id}: context_content_bbox is outside the saved mask")
    mask_content = mask_canvas.crop(content_box)
    context_size = (context_box[2] - context_box[0], context_box[3] - context_box[1])
    mask_full_scale = mask_content.resize(context_size, Image.Resampling.BILINEAR)

    def composite(context_path: Path):
        with Image.open(context_path) as opened:
            generated = opened.convert("RGB")
        generated = generated.resize(context_size, Image.Resampling.LANCZOS)
        output = original.copy()
        output.paste(generated, (context_box[0], context_box[1]), mask_full_scale)
        return output

    # The red rectangle is drawn only on the source reference to help locate the
    # edited word in a large full scene. Generated A/B images remain untouched.
    source_display = original.copy()
    thickness = max(3, min(original.size) // 400)
    draw = ImageDraw.Draw(source_display)
    for offset in range(thickness):
        draw.rectangle((max(0, edit_box[0] - offset), max(0, edit_box[1] - offset),
                        min(original.width - 1, edit_box[2] + offset),
                        min(original.height - 1, edit_box[3] + offset)),
                       outline=(230, 25, 25))

    source_dest = images_dir / f"{review_id}_source_full.jpg"
    baseline_dest = images_dir / f"{review_id}_baseline_full.jpg"
    adapted_dest = images_dir / f"{review_id}_adapted_full.jpg"
    hashes = {
        "source": save_full_review_image(source_display, source_dest),
        "baseline": save_full_review_image(composite(baseline_context), baseline_dest),
        "adapted": save_full_review_image(composite(adapted_context), adapted_dest),
    }
    return {
        "source_path": source_dest,
        "baseline_path": baseline_dest,
        "adapted_path": adapted_dest,
        "hashes": hashes,
        "full_scene_original": str(full_scene_path),
        "full_scene_size": list(original.size),
        "context_bbox_full_scene": list(context_box),
        "edit_bbox_full_scene": list(edit_box),
        "baseline_generated_context": str(baseline_context),
        "adapted_generated_context": str(adapted_context),
        "mask_original": str(input_mask),
        "mask_sha256": sha256(input_mask),
    }


def html_document(payload: dict) -> str:
    payload_text = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    template = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stage 11 blinded Arabic review</title>
<style>
body{font:16px system-ui,sans-serif;max-width:1400px;margin:1.5rem auto;padding:0 1rem;color:#17212b;background:#f7f8fa}
h1{margin-bottom:.4rem}.notice{background:#fff7d6;border:1px solid #ead88d;padding:1rem;border-radius:8px;line-height:1.45}
.toolbar{position:sticky;top:0;z-index:5;background:#eef3f8;border:1px solid #bdcbd8;padding:.8rem;border-radius:8px;margin:1rem 0;display:flex;gap:.8rem;align-items:center;flex-wrap:wrap}
button{padding:.65rem 1rem;font:inherit;font-weight:700;cursor:pointer}.reviewer{min-width:240px;padding:.55rem;font:inherit}
.card{background:white;border:1px solid #cbd3dc;border-radius:10px;padding:1rem;margin:1rem 0}.card.done{border:2px solid #238636}
.target{font-size:2rem;direction:rtl;text-align:center;margin:.4rem}.subset{color:#596675;font-size:.9rem}
.images{display:grid;grid-template-columns:repeat(3,minmax(280px,1fr));gap:1rem;align-items:start}
figure{margin:0;background:#f4f5f7;padding:.6rem;border-radius:7px}figcaption{font-weight:750;text-align:center;margin-bottom:.5rem}
img{display:block;width:100%;height:500px;object-fit:contain;background:#ddd}a{color:inherit}.questions{margin-top:1rem;overflow-x:auto}
table{border-collapse:collapse;width:100%}th,td{border:1px solid #d4dae0;padding:.55rem;text-align:left}th{background:#edf1f5}
select,textarea{width:100%;box-sizing:border-box;padding:.48rem;font:inherit}textarea{min-height:50px}
@media(max-width:850px){.images{grid-template-columns:1fr}img{height:250px}}
</style></head><body>
<h1>Stage 11: blinded Arabic human review</h1>
<div class="notice"><strong>Purpose:</strong> compare two anonymous systems using complete full-resolution scenes. No cropped result is used. The Arabic shown above each card is the replacement target; the red rectangle on the original full scene identifies the edited location. Do not use OCR or inspect the private answer key. “Exact” means every target letter and displayed diacritic is present in the correct order. Judge readability, dots and joins directly from the full image. Click any image to inspect its full resolution. The 50 primary pairs estimate performance; 10 diagnostic pairs examine known difficult cases and are reported separately.</div>
<div class="toolbar"><label>Reviewer ID <input class="reviewer" id="reviewer" placeholder="e.g., reviewer_1"></label><strong id="progress"></strong><button id="download" type="button">Download completed CSV</button></div>
<main id="cards"></main>
<script type="application/json" id="payload">__PAYLOAD__</script>
<script>
const payload=JSON.parse(document.getElementById('payload').textContent);
const choices=[['','Select'],['a_only','A only'],['b_only','B only'],['both','Both'],['neither','Neither'],['uncertain','Uncertain']];
const preferences=[['','Select'],['a','System A'],['b','System B'],['tie','Tie'],['uncertain','Uncertain']];
const storageKey='stage11-'+payload.lock_id;
let state={}; try{state=JSON.parse(localStorage.getItem(storageKey)||'{}')}catch(e){state={}}
const reviewer=document.getElementById('reviewer');reviewer.value=state.reviewer_id||'';
function esc(v){return String(v??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')}
function optionHTML(list,value){return list.map(([v,t])=>`<option value="${v}" ${v===value?'selected':''}>${t}</option>`).join('')}
function complete(r){return ['exact_choice','readable_choice','dots_choice','joins_choice','preference'].every(k=>r[k])}
function save(){state.reviewer_id=reviewer.value.trim();localStorage.setItem(storageKey,JSON.stringify(state));showProgress()}
function showProgress(){let n=payload.rows.filter(r=>complete(state[r.review_id]||{})).length;document.getElementById('progress').textContent=`${n} of ${payload.rows.length} pairs complete`;payload.rows.forEach(r=>document.getElementById(r.review_id).classList.toggle('done',complete(state[r.review_id]||{})))}
reviewer.addEventListener('input',save);
const cards=document.getElementById('cards');
for(const r of payload.rows){const saved=state[r.review_id]||{};const section=document.createElement('section');section.className='card';section.id=r.review_id;
section.innerHTML=`<div class="subset">${esc(r.review_id)} — ${esc(r.subset)} sample — full scene</div><div class="target" lang="ar">${esc(r.target_text)}</div><div class="images"><figure><figcaption>Original full scene (red box = edit)</figcaption><a href="${esc(r.source_image)}" target="_blank"><img src="${esc(r.source_image)}"></a></figure><figure><figcaption>System A — full scene</figcaption><a href="${esc(r.a_image)}" target="_blank"><img src="${esc(r.a_image)}"></a></figure><figure><figcaption>System B — full scene</figcaption><a href="${esc(r.b_image)}" target="_blank"><img src="${esc(r.b_image)}"></a></figure></div><div class="questions"><table><thead><tr><th>Question</th><th>Answer</th></tr></thead><tbody><tr><td>Which system writes the complete target exactly?</td><td><select data-key="exact_choice">${optionHTML(choices,saved.exact_choice||'')}</select></td></tr><tr><td>Which system is readable as Arabic?</td><td><select data-key="readable_choice">${optionHTML(choices,saved.readable_choice||'')}</select></td></tr><tr><td>Which system has correct dots?</td><td><select data-key="dots_choice">${optionHTML(choices,saved.dots_choice||'')}</select></td></tr><tr><td>Which system has correct letter joins?</td><td><select data-key="joins_choice">${optionHTML(choices,saved.joins_choice||'')}</select></td></tr><tr><td>Overall preferred output</td><td><select data-key="preference">${optionHTML(preferences,saved.preference||'')}</select></td></tr><tr><td>Optional note</td><td><textarea data-key="notes">${esc(saved.notes||'')}</textarea></td></tr></tbody></table></div>`;
for(const field of section.querySelectorAll('[data-key]')){field.addEventListener('input',()=>{state[r.review_id]=state[r.review_id]||{};state[r.review_id][field.dataset.key]=field.value;save()})}cards.append(section)}
function csvCell(v){return '"'+String(v??'').replaceAll('"','""')+'"'}
document.getElementById('download').addEventListener('click',()=>{save();if(!state.reviewer_id){alert('Enter a reviewer ID first.');return}const missing=payload.rows.filter(r=>!complete(state[r.review_id]||{}));if(missing.length){alert(`Complete all questions first. ${missing.length} pairs remain.`);return}const columns=payload.columns;const lines=[columns.map(csvCell).join(',')];for(const r of payload.rows){const s=state[r.review_id]||{};const row={review_id:r.review_id,pair_id:r.pair_id,subset:r.subset,target_text:r.target_text,reviewer_id:state.reviewer_id,exact_choice:s.exact_choice,readable_choice:s.readable_choice,dots_choice:s.dots_choice,joins_choice:s.joins_choice,preference:s.preference,notes:s.notes||''};lines.push(columns.map(k=>csvCell(row[k])).join(','))}const blob=new Blob(['\uFEFF'+lines.join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='stage11_review.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),3000)});
showProgress();
</script></body></html>'''
    return template.replace("__PAYLOAD__", payload_text)


def prepare(args) -> None:
    rows = read_csv(args.pairwise)
    validate_pairwise(rows)
    primary, diagnostic = choose_sample(rows, args.seed)
    selected = []
    for row in primary:
        copy = dict(row)
        copy["subset"] = "primary"
        copy["diagnostic_reason"] = ""
        selected.append(copy)
    for row in diagnostic:
        row["subset"] = "diagnostic"
        selected.append(row)
    selected.sort(key=lambda r: stable_key(args.seed, "review_order", r["pair_id"]))

    configuration = {
        "schema": VERSION,
        "script_sha256": sha256(Path(__file__)),
        "pairwise_sha256": sha256(args.pairwise),
        "seed": args.seed,
        "primary_size": PRIMARY_SIZE,
        "diagnostic_size": DIAGNOSTIC_SIZE,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    lock_path = args.output / "stage11_lock.json"
    if lock_path.is_file() and json.loads(lock_path.read_text(encoding="utf-8")) != configuration:
        raise RuntimeError("Stage 11 inputs/settings changed. Preserve this folder and use --output stage11_human_evaluation_full_scene_v2")
    write_json(lock_path, configuration)

    images_dir = args.output / "images"
    manifest, answer_rows = [], []
    for index, row in enumerate(selected, 1):
        pair_id = row["pair_id"]
        review_id = f"R{index:03d}"
        full_assets = build_full_scene_assets(args.repo, args.baseline, args.adapted,
                                              row, review_id, images_dir)
        swap = int(stable_key(args.seed, "ab", pair_id), 16) % 2 == 1
        a_model, b_model = ("adapted", "baseline") if swap else ("baseline", "adapted")
        model_paths = {"baseline": full_assets["baseline_path"],
                       "adapted": full_assets["adapted_path"]}
        model_hashes = {"baseline": full_assets["hashes"]["baseline"],
                        "adapted": full_assets["hashes"]["adapted"]}
        a_source, b_source = model_paths[a_model], model_paths[b_model]
        a_dest = images_dir / f"{review_id}_A_full.jpg"
        b_dest = images_dir / f"{review_id}_B_full.jpg"
        if a_source != a_dest:
            os.replace(a_source, a_dest)
        if b_source != b_dest:
            os.replace(b_source, b_dest)
        source_dest = full_assets["source_path"]
        public = {
            "review_id": review_id,
            "pair_id": pair_id,
            "subset": row["subset"],
            "target_text": row["target_text"],
            "source_image": f"images/{source_dest.name}",
            "a_image": f"images/{a_dest.name}",
            "b_image": f"images/{b_dest.name}",
        }
        manifest.append(public)
        answer_rows.append({
            **public,
            "cluster_id": row["cluster_id"],
            "diagnostic_reason": row.get("diagnostic_reason", ""),
            "system_a": a_model,
            "system_b": b_model,
            "source_original": full_assets["full_scene_original"],
            "baseline_generated_context": full_assets["baseline_generated_context"],
            "adapted_generated_context": full_assets["adapted_generated_context"],
            "source_display_sha256": full_assets["hashes"]["source"],
            "system_a_sha256": model_hashes[a_model],
            "system_b_sha256": model_hashes[b_model],
            "full_scene_size": full_assets["full_scene_size"],
            "context_bbox_full_scene": full_assets["context_bbox_full_scene"],
            "edit_bbox_full_scene": full_assets["edit_bbox_full_scene"],
            "mask_original": full_assets["mask_original"],
            "mask_sha256": full_assets["mask_sha256"],
            "stage10_exact_transition": row["exact_transition"],
            "stage10_structural_tags": row.get("structural_tags", ""),
        })

    lock_id = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()[:16]
    payload = {"schema": VERSION, "lock_id": lock_id, "columns": list(REVIEW_COLUMNS), "rows": manifest}
    write_text(args.output / "blind_review.html", html_document(payload))
    public_fields = ["review_id", "pair_id", "subset", "target_text", "source_image", "a_image", "b_image"]
    write_csv(args.output / "blinded_manifest.csv", manifest, public_fields)
    write_json(args.output / "private" / "answer_key.json", {"schema": VERSION, "rows": answer_rows})
    instructions = """STAGE 11 FAST FULL-SCENE REVIEW\n\n1. Extract stage11_review_bundle.zip on your own computer.\n2. Open blind_review.html in Chrome or Edge. Keep the images folder beside it.\n3. Enter a reviewer ID and complete all 60 pairs.\n4. Click Download completed CSV.\n5. Copy stage11_review.csv into stage11_human_evaluation_full_scene on the cluster.\n6. Run: python stage11_textflux.py report\n\nAll displayed panels are complete full-resolution scenes. The source has a red rectangle only to locate the edited word; System A/B images have no overlay. Click an image to inspect its full resolution.\nDo not open private/answer_key.json before completing the review.\nThe 50 primary pairs determine the human metrics. The 10 diagnostic pairs are reported separately.\n"""
    write_text(args.output / "README_REVIEW.txt", instructions)
    bundle = args.output / "stage11_review_bundle.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in [args.output / "blind_review.html", args.output / "blinded_manifest.csv", args.output / "README_REVIEW.txt"]:
            archive.write(path, path.relative_to(args.output))
        for path in sorted(images_dir.glob("*.jpg")):
            archive.write(path, path.relative_to(args.output))
    write_json(args.output / "stage11_provenance.json", {
        **configuration,
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "pairs": len(manifest),
        "primary_pairs": PRIMARY_SIZE,
        "diagnostic_pairs": DIAGNOSTIC_SIZE,
        "review_bundle_sha256": sha256(bundle),
    })
    print("Stage 11 full-scene review package prepared successfully.")
    print(f"Review bundle: {bundle}")
    print("Download/extract that ZIP, open blind_review.html, complete it, and return stage11_review.csv.")
    print("Then run: python stage11_textflux.py report")


def exact_binomial_two_sided(gained: int, lost: int) -> float | None:
    n = gained + lost
    if n == 0:
        return None
    low = min(gained, lost)
    probability = sum(math.comb(n, k) for k in range(low + 1)) / (2 ** n)
    return min(1.0, 2 * probability)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def cluster_bootstrap(rows: list[dict], metric: str, seed: int, draws: int = 10000) -> tuple[float | None, float | None]:
    valid = [r for r in rows if r[f"baseline_{metric}"] is not None and r[f"adapted_{metric}"] is not None]
    groups = defaultdict(list)
    for row in valid:
        groups[row["cluster_id"]].append(row)
    keys = sorted(groups)
    if not keys:
        return None, None
    rng = random.Random(seed)
    changes = []
    for _ in range(draws):
        sampled = []
        for _ in keys:
            sampled.extend(groups[rng.choice(keys)])
        changes.append(sum(r[f"adapted_{metric}"] - r[f"baseline_{metric}"] for r in sampled) / len(sampled))
    return percentile(changes, .025), percentile(changes, .975)


def decode_choice(choice: str, system_a: str, system_b: str) -> tuple[int | None, int | None]:
    if choice == "uncertain":
        return None, None
    a_value = 1 if choice in {"a_only", "both"} else 0
    b_value = 1 if choice in {"b_only", "both"} else 0
    values = {system_a: a_value, system_b: b_value}
    return values["baseline"], values["adapted"]


def load_reviews(paths: list[Path], answer_map: dict[str, dict]) -> list[dict]:
    reviews = []
    expected_ids = set(answer_map)
    for path in paths:
        rows = read_csv(path)
        if set(rows[0]) != set(REVIEW_COLUMNS):
            missing = sorted(set(REVIEW_COLUMNS) - set(rows[0]))
            raise ValueError(f"{path}: missing review columns: {', '.join(missing)}")
        ids = [r["review_id"].strip() for r in rows]
        if len(rows) != PRIMARY_SIZE + DIAGNOSTIC_SIZE or set(ids) != expected_ids or len(set(ids)) != len(ids):
            raise ValueError(f"{path}: review IDs do not match the locked 60-pair form")
        reviewer_ids = {r["reviewer_id"].strip() for r in rows}
        if len(reviewer_ids) != 1 or not next(iter(reviewer_ids)):
            raise ValueError(f"{path}: use one nonblank reviewer ID throughout the file")
        for row in rows:
            answer = answer_map[row["review_id"]]
            if row["pair_id"] != answer["pair_id"] or row["subset"] != answer["subset"] or row["target_text"] != answer["target_text"]:
                raise ValueError(f"{path}/{row['review_id']}: locked identity fields changed")
            for metric in METRICS:
                value = row[f"{metric}_choice"].strip().lower()
                if value not in CHOICES:
                    raise ValueError(f"{path}/{row['review_id']}: invalid {metric} choice: {value!r}")
                row[f"{metric}_choice"] = value
            row["preference"] = row["preference"].strip().lower()
            if row["preference"] not in PREFERENCE_CHOICES:
                raise ValueError(f"{path}/{row['review_id']}: invalid preference: {row['preference']!r}")
        reviews.append({"path": str(path), "reviewer_id": next(iter(reviewer_ids)), "rows": rows})
    return reviews


def unblind(review: dict, answer_map: dict[str, dict]) -> list[dict]:
    output = []
    for row in review["rows"]:
        answer = answer_map[row["review_id"]]
        result = {
            "reviewer_id": review["reviewer_id"],
            "review_id": row["review_id"],
            "pair_id": row["pair_id"],
            "subset": row["subset"],
            "target_text": row["target_text"],
            "cluster_id": answer["cluster_id"],
            "diagnostic_reason": answer.get("diagnostic_reason", ""),
            "system_a": answer["system_a"],
            "system_b": answer["system_b"],
            "notes": row.get("notes", ""),
        }
        for metric in METRICS:
            baseline, adapted = decode_choice(row[f"{metric}_choice"], answer["system_a"], answer["system_b"])
            result[f"baseline_{metric}"] = baseline
            result[f"adapted_{metric}"] = adapted
            result[f"{metric}_choice"] = row[f"{metric}_choice"]
        preference = row["preference"]
        if preference in {"a", "b"}:
            result["preferred_model"] = answer[f"system_{preference}"]
        else:
            result["preferred_model"] = preference
        output.append(result)
    return output


def metric_summary(rows: list[dict], metric: str, seed: int) -> dict:
    valid = [r for r in rows if r[f"baseline_{metric}"] is not None and r[f"adapted_{metric}"] is not None]
    if not valid:
        return {"metric": metric, "pairs": 0}
    baseline = sum(r[f"baseline_{metric}"] for r in valid)
    adapted = sum(r[f"adapted_{metric}"] for r in valid)
    gained = sum(r[f"baseline_{metric}"] == 0 and r[f"adapted_{metric}"] == 1 for r in valid)
    lost = sum(r[f"baseline_{metric}"] == 1 and r[f"adapted_{metric}"] == 0 for r in valid)
    low, high = cluster_bootstrap(valid, metric, seed)
    return {
        "metric": metric,
        "pairs": len(valid),
        "uncertain_pairs": len(rows) - len(valid),
        "baseline_yes": baseline,
        "baseline_fraction": baseline / len(valid),
        "adapted_yes": adapted,
        "adapted_fraction": adapted / len(valid),
        "change_adapted_minus_baseline": (adapted - baseline) / len(valid),
        "gained": gained,
        "lost": lost,
        "both_yes": sum(r[f"baseline_{metric}"] == 1 and r[f"adapted_{metric}"] == 1 for r in valid),
        "both_no": sum(r[f"baseline_{metric}"] == 0 and r[f"adapted_{metric}"] == 0 for r in valid),
        "mcnemar_exact_two_sided_p": exact_binomial_two_sided(gained, lost),
        "exploratory_cluster_95_ci_change": [low, high],
    }


def cohen_kappa(values_a: list[str], values_b: list[str]) -> tuple[int, float | None, float | None]:
    pairs = [(a, b) for a, b in zip(values_a, values_b) if a != "uncertain" and b != "uncertain"]
    if not pairs:
        return 0, None, None
    agree = sum(a == b for a, b in pairs) / len(pairs)
    cats = sorted({x for pair in pairs for x in pair})
    expected = sum((sum(a == c for a, _ in pairs) / len(pairs)) *
                   (sum(b == c for _, b in pairs) / len(pairs)) for c in cats)
    kappa = None if math.isclose(expected, 1.0) else (agree - expected) / (1 - expected)
    return len(pairs), agree, kappa


def report(args) -> None:
    key_path = args.output / "private" / "answer_key.json"
    lock_path = args.output / "stage11_lock.json"
    if not key_path.is_file() or not lock_path.is_file():
        raise RuntimeError("Run Stage 11 prepare before report")
    answer_data = json.loads(key_path.read_text(encoding="utf-8"))
    answer_rows = answer_data.get("rows", [])
    answer_map = {r["review_id"]: r for r in answer_rows}
    if len(answer_map) != PRIMARY_SIZE + DIAGNOSTIC_SIZE:
        raise ValueError("Private answer key is incomplete")
    review_paths = args.review_csv or [args.output / "stage11_review.csv"]
    review_paths = [p if p.is_absolute() else (args.repo / p).resolve() for p in review_paths]
    reviews = load_reviews(review_paths, answer_map)
    unblinded = [unblind(review, answer_map) for review in reviews]
    primary_reviewer = reviews[0]["reviewer_id"]
    primary_rows = [r for r in unblinded[0] if r["subset"] == "primary"]
    diagnostic_rows = [r for r in unblinded[0] if r["subset"] == "diagnostic"]
    metrics = {metric: metric_summary(primary_rows, metric, args.seed + i) for i, metric in enumerate(METRICS)}

    preference_counts = Counter(r["preferred_model"] for r in primary_rows)
    diagnostic_preference = Counter(r["preferred_model"] for r in diagnostic_rows)
    agreement = []
    if len(unblinded) > 1:
        first_raw = {r["review_id"]: r for r in reviews[0]["rows"]}
        for j in range(1, len(reviews)):
            second_raw = {r["review_id"]: r for r in reviews[j]["rows"]}
            common = sorted(set(first_raw) & set(second_raw))
            for metric in METRICS:
                a = [first_raw[k][f"{metric}_choice"] for k in common]
                b = [second_raw[k][f"{metric}_choice"] for k in common]
                n, percent, kappa = cohen_kappa(a, b)
                agreement.append({"reviewer_1": primary_reviewer, "reviewer_2": reviews[j]["reviewer_id"],
                                  "metric": metric, "pairs": n, "percent_agreement": percent,
                                  "cohen_kappa": kappa})
            a = [first_raw[k]["preference"] for k in common]
            b = [second_raw[k]["preference"] for k in common]
            n, percent, kappa = cohen_kappa(a, b)
            agreement.append({"reviewer_1": primary_reviewer, "reviewer_2": reviews[j]["reviewer_id"],
                              "metric": "preference", "pairs": n, "percent_agreement": percent,
                              "cohen_kappa": kappa})

    combined_rows = [row for reviewer_rows in unblinded for row in reviewer_rows]
    output_fields = [
        "reviewer_id", "review_id", "pair_id", "subset", "target_text", "cluster_id",
        "diagnostic_reason", "system_a", "system_b",
        "baseline_exact", "adapted_exact", "baseline_readable", "adapted_readable",
        "baseline_dots", "adapted_dots", "baseline_joins", "adapted_joins",
        "preferred_model", "notes",
    ]
    write_csv(args.output / "reviewer_unblinded.csv", combined_rows, output_fields)
    if agreement:
        write_csv(args.output / "reviewer_agreement.csv", agreement,
                  ["reviewer_1", "reviewer_2", "metric", "pairs", "percent_agreement", "cohen_kappa"])
    result = {
        "schema": VERSION,
        "primary_reviewer": primary_reviewer,
        "review_files": [r["path"] for r in reviews],
        "primary_pairs": len(primary_rows),
        "diagnostic_pairs": len(diagnostic_rows),
        "metrics_primary_sample": metrics,
        "preferences_primary": dict(preference_counts),
        "preferences_diagnostic": dict(diagnostic_preference),
        "reviewer_agreement": agreement,
        "limitations": [
            "Human accuracy estimates use a 50-pair random subset of the locked 200-pair exploratory test.",
            "The 10 difficult diagnostic examples are reported separately and are not included in primary rates.",
            "This evaluation does not capture training-seed variation or population-wide Arabic performance.",
            "A single-reviewer result has no inter-rater reliability estimate." if len(reviews) == 1 else
            "Reviewer agreement is reported on overlapping reviewed pairs.",
        ],
    }
    write_json(args.output / "stage11_metrics.json", result)
    lines = [
        "Stage 11 TextFlux blinded Arabic human validation",
        f"Primary reviewer: {primary_reviewer}",
        f"Primary random sample: {len(primary_rows)} pairs",
        f"Separate diagnostic sample: {len(diagnostic_rows)} pairs",
        f"Reviewers supplied: {len(reviews)}",
        "",
        "Primary sample results (adapted minus baseline):",
    ]
    for metric in METRICS:
        item = metrics[metric]
        if not item.get("pairs"):
            lines.append(f"  {metric}: no determinate judgments")
            continue
        low, high = item["exploratory_cluster_95_ci_change"]
        p = item["mcnemar_exact_two_sided_p"]
        lines.append(
            f"  {metric}: baseline {item['baseline_yes']}/{item['pairs']} "
            f"({item['baseline_fraction']:.3f}); adapted {item['adapted_yes']}/{item['pairs']} "
            f"({item['adapted_fraction']:.3f}); change={item['change_adapted_minus_baseline']:+.3f}; "
            f"cluster 95% CI=[{low:.3f}, {high:.3f}]; McNemar p={p if p is not None else 'NA'}; "
            f"uncertain={item['uncertain_pairs']}"
        )
    lines.extend([
        "",
        "Overall preference on the primary sample: " + ", ".join(f"{k}={v}" for k, v in sorted(preference_counts.items())),
        "Diagnostic preference (not an accuracy estimate): " + ", ".join(f"{k}={v}" for k, v in sorted(diagnostic_preference.items())),
        "",
    ])
    if agreement:
        lines.append("Reviewer agreement was calculated; see reviewer_agreement.csv.")
    else:
        lines.append("One reviewer was supplied; inter-rater agreement is therefore unavailable.")
    lines.extend([
        "The 50 primary pairs support a compact supplementary human check, not a population-wide Arabic benchmark.",
        "The 10 diagnostic pairs must never be combined with the primary accuracy percentages.",
        "COMPLETE: Stage 11 human validation finished. Stop experiments and proceed to paper writing.",
        "",
    ])
    write_text(args.output / "stage11_summary.txt", "\n".join(lines))
    print("\n".join(lines))
    print(f"Saved: {args.output / 'stage11_summary.txt'}")


def status(args) -> None:
    print(f"Stage 11 output: {args.output}")
    for name in ["stage11_review_bundle.zip", "stage11_review.csv", "stage11_summary.txt", "stage11_metrics.json"]:
        path = args.output / name
        print(f"{'FOUND' if path.is_file() else 'MISSING'}: {path}")
    if (args.output / "stage11_summary.txt").is_file():
        print("\n" + (args.output / "stage11_summary.txt").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", nargs="?", choices=("prepare", "report", "status"), default="prepare")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--pairwise", type=Path, default=DEFAULT_PAIRWISE)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--adapted", type=Path, default=DEFAULT_ADAPTED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--review-csv", type=Path, action="append",
                        help="Completed review CSV. Repeat for an optional second reviewer; the first is primary.")
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    for key in ("pairwise", "baseline", "adapted", "output"):
        value = getattr(args, key)
        setattr(args, key, (value if value.is_absolute() else args.repo / value).resolve())
    if args.seed < 0:
        parser.error("Seed must be nonnegative")
    protected = [args.baseline, args.adapted, args.repo / "stage10_arabic_analysis"]
    if args.output == args.repo or any(args.output == p or args.output.is_relative_to(p) for p in protected):
        parser.error("Use a separate Stage 11 output folder outside Stage 8, 9 and 10")
    try:
        if args.action == "prepare":
            prepare(args)
        elif args.action == "report":
            report(args)
        else:
            status(args)
    except Exception as exc:
        print(f"Stage 11 FAILED: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()