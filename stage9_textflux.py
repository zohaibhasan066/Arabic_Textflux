"""Stage 9: controlled Arabic LoRA adaptation of TextFlux.

Stage 8 measured the unchanged pretrained TextFlux baseline.  Stage 9 keeps
the FLUX/TextFlux architecture unchanged and continues only the official
rank-128 LoRA on the locked Stage 7 Arabic training split.  Validation and the
locked 200-pair official test remain disjoint.  The same Stage 8 inference and
OCR protocol is reused so baseline/adapted numbers are directly comparable.

Recommended workflow (from the TextFlux repository root):

    python stage9_textflux.py prepare
    python stage9_textflux.py reference-audit
    sbatch --export=ALL,STAGE9_MODE=smoke sbatch_my_script9.slurm
    sbatch --export=ALL,STAGE9_MODE=train sbatch_my_script9.slurm
    sbatch --export=ALL,STAGE9_MODE=validate sbatch_my_script9.slurm
    sbatch --export=ALL,STAGE9_MODE=evaluate sbatch_my_script9.slurm
    python stage9_textflux.py report

The smoke run has a separate output folder and never becomes the experiment
checkpoint.  GPU actions are resumable.  No manual CSV is required.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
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

from PIL import Image, ImageDraw, ImageFont


STAGE7_PREPARED = Path("stage7_arabic_dataset/prepared")
STAGE8_ROOT = Path("stage8_arabic_baseline_context")
STAGE9_ROOT = Path("stage9_arabic_lora")

TRAIN_MANIFEST = "train_manifest.csv"
VALIDATION_MANIFEST = "validation_manifest.csv"
TEST_MANIFEST = "test_core_200.csv"
BASELINE_CHECKPOINT_DIR = Path("weights/textflux-lora-beta")
BASELINE_CHECKPOINT = BASELINE_CHECKPOINT_DIR / "pytorch_lora_weights.safetensors"
FONT_FILE = Path("resource/font/Arial-Unicode-Regular.ttf")
UPSTREAM_TRAINER = Path("scripts/train_lora.py")
ENGINE_FILE = Path("run_inference_lora.py")
CONDA_ENV_NAME = "arabic_textflux"

# Pre-registered pilot training protocol for one 48 GiB A6000-class GPU.
TRAIN_SEED = 42
MAX_TRAIN_STEPS = 1000
CHECKPOINT_EVERY = 250
GRADIENT_ACCUMULATION = 8
LEARNING_RATE = 2e-5
LORA_RANK = 128
TRAIN_RESOLUTION = 512
VALIDATION_PROBE_SIZE = 30

MODEL_ID = "black-forest-labs/FLUX.1-Fill-dev"
OCR_MODEL = "arabic_PP-OCRv5_mobile_rec"
OCR_VERSION = "PP-OCRv5"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def write_json(path: Path, value: object) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_csv(path: Path, fields: Iterable[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def repo_path(repo: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repo / path


def relative(repo: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def stage_paths(repo: Path) -> dict[str, Path]:
    root = repo / STAGE9_ROOT
    prepared = root / "prepared"
    return {
        "root": root,
        "prepared": prepared,
        "runtime": root / "runtime",
        "train_manifest": prepared / "train_clean.csv",
        "validation_manifest": prepared / "validation_clean.csv",
        "validation_probe": prepared / "validation_probe_30.csv",
        "quarantine": prepared / "leakage_quarantine.csv",
        "experiment": prepared / "experiment.json",
        "preview": prepared / "training_preview.png",
        "preview_dir": prepared / "preview_samples",
        "reference_csv": root / "reference_ocr_audit.csv",
        "reference_metrics": root / "reference_ocr_metrics.json",
        "training": root / "training",
        "smoke_training": root / "smoke_training",
        "training_receipt": root / "training_receipt.json",
        "comparison": root / "stage9_comparison.json",
        "summary": root / "stage9_summary.txt",
    }


def _required_stage7(repo: Path) -> tuple[dict, dict, dict[str, tuple[list[str], list[dict[str, str]]]]]:
    prepared = repo / STAGE7_PREPARED
    needed = [
        prepared / "dataset_lock.json", prepared / "audit_summary.json",
        prepared / "stage7_summary.txt", prepared / TRAIN_MANIFEST,
        prepared / VALIDATION_MANIFEST, prepared / TEST_MANIFEST,
    ]
    missing = [str(path) for path in needed if not path.is_file()]
    if missing:
        raise FileNotFoundError("Stage 9 requires completed Stage 7 files:\n" + "\n".join(missing))
    report = (prepared / "stage7_summary.txt").read_text(encoding="utf-8", errors="replace")
    if "PASS: the Arabic dataset" not in report:
        raise RuntimeError("Stage 7 is not PASS. Finish Stage 7 before Stage 9.")
    lock = json.loads((prepared / "dataset_lock.json").read_text(encoding="utf-8"))
    audit = json.loads((prepared / "audit_summary.json").read_text(encoding="utf-8"))
    if audit.get("errors") != 0 or not audit.get("ready_to_lock"):
        raise RuntimeError("The Stage 7 audit is not locked and error-free.")
    manifests = {
        "train": read_csv(prepared / TRAIN_MANIFEST),
        "validation": read_csv(prepared / VALIDATION_MANIFEST),
        "test": read_csv(prepared / TEST_MANIFEST),
    }
    expected = {
        "train": int(lock.get("research_split_counts", {}).get("train", -1)),
        "validation": int(lock.get("research_split_counts", {}).get("validation", -1)),
        "test": int(lock.get("core_test_size", -1)),
    }
    required = {
        "pair_id", "official_split", "research_split", "source_crop",
        "target_crop", "full_scene", "source_text", "target_text",
        "source_sha256", "target_sha256", "target_nfc",
    }
    all_ids: set[str] = set()
    for split, (fields, rows) in manifests.items():
        absent = required.difference(fields)
        if absent:
            raise ValueError(f"Stage 7 {split} manifest lacks: {sorted(absent)}")
        if len(rows) != expected[split]:
            raise RuntimeError(
                f"Stage 7 lock expects {expected[split]} {split} rows; found {len(rows)}."
            )
        for row in rows:
            pair_id = row["pair_id"].strip()
            if not pair_id or pair_id in all_ids:
                raise ValueError(f"Empty/duplicate Stage 7 pair ID: {pair_id!r}")
            all_ids.add(pair_id)
            if row["research_split"].strip() != split:
                raise RuntimeError(f"Wrong split for {pair_id}: {row['research_split']}")
            target = unicodedata.normalize("NFC", row["target_text"].strip())
            if not target or "\n" in target or "\r" in target:
                raise ValueError(f"Invalid single-line target for {pair_id}: {target!r}")
            if row["target_nfc"].strip() and row["target_nfc"].strip() != target:
                raise RuntimeError(f"NFC mismatch for {pair_id}")
            row["target_text"] = target
    return lock, audit, manifests


def _image_hash_verified(repo: Path, path_value: str, expected: str, cache: dict[Path, str]) -> str:
    path = repo_path(repo, path_value)
    if not path.is_file():
        raise FileNotFoundError(f"Locked Stage 7 image is missing: {path}")
    if path not in cache:
        cache[path] = sha256_file(path)
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            raise RuntimeError(f"Unreadable locked image {path}: {exc}") from exc
    if expected and cache[path] != expected:
        raise RuntimeError(f"Locked Stage 7 image changed: {path}")
    return cache[path]


def _prepare_clean_manifests(
    repo: Path, lock: dict, manifests: dict[str, tuple[list[str], list[dict[str, str]]]]
) -> tuple[list[dict], list[dict], list[dict], list[str], list[dict]]:
    cache: dict[Path, str] = {}
    original_fields = manifests["train"][0]
    fields = list(original_fields)
    if "full_scene_sha256" not in fields:
        fields.append("full_scene_sha256")
    rows_by_split: dict[str, list[dict]] = {}
    for split, (_manifest_fields, rows) in manifests.items():
        enriched = []
        for index, original in enumerate(rows, 1):
            row = dict(original)
            _image_hash_verified(repo, row["source_crop"], row["source_sha256"], cache)
            _image_hash_verified(repo, row["target_crop"], row["target_sha256"], cache)
            row["full_scene_sha256"] = _image_hash_verified(repo, row["full_scene"], "", cache)
            enriched.append(row)
            if index % 500 == 0:
                print(f"Verified {split} images: {index}/{len(rows)}", flush=True)
        rows_by_split[split] = enriched

    def image_hashes(row: dict) -> set[str]:
        return {row["source_sha256"], row["target_sha256"], row["full_scene_sha256"]}

    test_hashes = set().union(*(image_hashes(row) for row in rows_by_split["test"]))
    validation_clean, quarantine = [], []
    for row in rows_by_split["validation"]:
        overlaps = sorted(image_hashes(row).intersection(test_hashes))
        if overlaps:
            quarantine.append({
                "pair_id": row["pair_id"], "original_split": "validation",
                "reason": "shares_image_with_locked_test", "shared_sha256": ";".join(overlaps),
            })
        else:
            validation_clean.append(row)
    holdout_hashes = test_hashes.union(
        set().union(*(image_hashes(row) for row in validation_clean))
        if validation_clean else set()
    )
    train_clean = []
    for row in rows_by_split["train"]:
        overlaps = sorted(image_hashes(row).intersection(holdout_hashes))
        if overlaps:
            quarantine.append({
                "pair_id": row["pair_id"], "original_split": "train",
                "reason": "shares_image_with_validation_or_test",
                "shared_sha256": ";".join(overlaps),
            })
        else:
            train_clean.append(row)

    train_pairs = {(r["source_sha256"], r["target_sha256"]) for r in train_clean}
    holdout_pairs = {
        (r["source_sha256"], r["target_sha256"])
        for r in validation_clean + rows_by_split["test"]
    }
    if train_pairs.intersection(holdout_pairs):
        raise RuntimeError("An exact train/holdout pair remains after quarantine.")
    if not train_clean or len(validation_clean) < VALIDATION_PROBE_SIZE:
        raise RuntimeError("Too few clean Stage 9 training/validation pairs.")
    return train_clean, validation_clean, rows_by_split["test"], fields, quarantine


def training_protocol(repo: Path, lock: dict, counts: dict, quarantine_count: int) -> dict:
    trainer = repo / UPSTREAM_TRAINER
    dataset = repo / "stage9_dataset.py"
    return {
        "schema": "textflux-arabic-stage9-lora-v1",
        "stage": 9,
        "purpose": "controlled Arabic LoRA continuation; architecture unchanged",
        "dataset_fingerprint_sha256": lock.get("fingerprint_sha256"),
        "stage7_lock_sha256": sha256_file(repo / STAGE7_PREPARED / "dataset_lock.json"),
        "counts": counts,
        "quarantined_shared_image_pairs": quarantine_count,
        "base_model": MODEL_ID,
        "initial_lora": BASELINE_CHECKPOINT.as_posix(),
        "initial_lora_sha256": sha256_file(repo / BASELINE_CHECKPOINT),
        "upstream_trainer": UPSTREAM_TRAINER.as_posix(),
        "upstream_trainer_sha256": sha256_file(trainer),
        "dataset_adapter": "stage9_dataset.py",
        "dataset_adapter_sha256": sha256_file(dataset),
        "architecture_changed": False,
        "trainable_parameters": "official TextFlux transformer LoRA modules only",
        "lora_rank": LORA_RANK,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "max_train_steps": MAX_TRAIN_STEPS,
        "effective_batch_size": GRADIENT_ACCUMULATION,
        "train_batch_size": 1,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION,
        "gradient_checkpointing": True,
        "mixed_precision": "bf16",
        "resolution_long_side": TRAIN_RESOLUTION,
        "arabic_glyph_shaping": "Pillow RAQM required",
        "seed": TRAIN_SEED,
        "checkpointing_steps": CHECKPOINT_EVERY,
        "input_protocol": "source_context_letterbox_1024_v3",
        "test_protocol": {"seed": 42, "steps": 50, "guidance": 30.0},
        "test_checkpoint_rule": "final pre-registered step-1000 checkpoint; no test tuning",
        "manual_csv_required": False,
    }


def create_or_validate(path: Path, value: dict, label: str) -> None:
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != value:
            raise RuntimeError(
                f"{label} changed: {path}\nPreserve this Stage 9 folder and use a new "
                "experiment directory for a changed protocol."
            )
    else:
        write_json(path, value)


def _prepare_runtime(repo: Path, paths: dict[str, Path]) -> None:
    runtime = paths["runtime"]
    package = runtime / "image_datasets"
    package.mkdir(parents=True, exist_ok=True)
    atomic_text(package / "__init__.py", "\n")
    atomic_text(
        package / "dataset.py",
        "\"\"\"Stage 9 import bridge for the official TextFlux trainer.\"\"\"\n"
        "from stage9_dataset import DynamicConcatDataset\n",
    )
    source = (repo / UPSTREAM_TRAINER).read_text(encoding="utf-8")
    required = [
        "from image_datasets.dataset import DynamicConcatDataset",
        "transformer.add_adapter(transformer_lora_config)",
        "FluxFillPipeline.save_lora_weights",
        "accelerator.init_trackers(tracker_name, config=vars(args))",
    ]
    absent = [marker for marker in required if marker not in source]
    if absent:
        raise RuntimeError(
            "The upstream trainer is incompatible with Stage 9; missing markers: "
            + ", ".join(absent)
        )
    patched = source.replace("import swanlab\n", "")
    patched = patched.replace('swanlab.sync_wandb(mode="cloud", wandb_run=False)\n', "")
    patched = patched.replace(
        "log_with=args.report_to,",
        'log_with=None if args.report_to == "none" else args.report_to,',
    )
    patched = patched.replace(
        "if accelerator.is_main_process:\n        tracker_name = \"textflux-beta-lora\"\n"
        "        accelerator.init_trackers(tracker_name, config=vars(args))",
        "if accelerator.is_main_process and args.report_to != \"none\":\n"
        "        tracker_name = \"textflux-stage9-arabic-lora\"\n"
        "        accelerator.init_trackers(tracker_name, config=vars(args))",
    )
    patched_path = runtime / "train_lora_stage9.py"
    atomic_text(patched_path, patched)
    if "swanlab" in patched or 'log_with=None if args.report_to == "none"' not in patched:
        raise RuntimeError("Failed to make the logging-only Stage 9 trainer patch.")
    config = """compute_environment: LOCAL_MACHINE
debug: false
deepspeed_config:
  gradient_clipping: 1.0
  offload_optimizer_device: none
  offload_param_device: none
  zero3_init_flag: false
  zero_stage: 2
distributed_type: DEEPSPEED
downcast_bf16: 'no'
enable_cpu_affinity: false
machine_rank: 0
main_training_function: main
mixed_precision: bf16
num_machines: 1
num_processes: 1
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
"""
    atomic_text(runtime / "accelerate_stage9.yaml", config)
    write_json(runtime / "runtime_patch.json", {
        "purpose": "dataset injection and offline logging only; model/loss/optimizer math unchanged",
        "upstream_sha256": sha256_file(repo / UPSTREAM_TRAINER),
        "patched_sha256": sha256_file(patched_path),
    })


def _make_preview(repo: Path, paths: dict[str, Path], rows: list[dict]) -> None:
    from stage9_dataset import build_training_sample

    selected = sorted(rows, key=lambda r: stable_hash("stage9-preview-v1:" + r["pair_id"]))[:8]
    paths["preview_dir"].mkdir(parents=True, exist_ok=True)
    tiles = []
    records = []
    for row in selected:
        image, mask, metadata = build_training_sample(
            row, repo, repo / FONT_FILE, TRAIN_RESOLUTION
        )
        tinted = Image.blend(image, Image.new("RGB", image.size, "red"), 0.45)
        overlay = Image.composite(tinted, image, mask)
        tile = Image.new("RGB", (image.width * 2, image.height + 34), "white")
        tile.paste(image, (0, 34))
        tile.paste(overlay, (image.width, 34))
        ImageDraw.Draw(tile).text((8, 8), row["pair_id"], fill="black", font=ImageFont.load_default())
        output = paths["preview_dir"] / f"{row['pair_id']}.png"
        tile.save(output)
        tiles.append(tile)
        records.append({**metadata, "preview": relative(repo, output)})
    width = max(tile.width for tile in tiles)
    height = sum(tile.height for tile in tiles)
    sheet = Image.new("RGB", (width, height), "#dddddd")
    y = 0
    for tile in tiles:
        sheet.paste(tile, (0, y))
        y += tile.height
    sheet.save(paths["preview"])
    write_json(paths["prepared"] / "preview_index.json", records)


def prepare(repo: Path) -> None:
    for required in (
        repo / "stage8_textflux.py", repo / "stage9_dataset.py",
        repo / UPSTREAM_TRAINER, repo / ENGINE_FILE, repo / BASELINE_CHECKPOINT,
        repo / FONT_FILE,
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Missing Stage 9 prerequisite: {required}")
    lock, _audit, manifests = _required_stage7(repo)
    paths = stage_paths(repo)
    paths["prepared"].mkdir(parents=True, exist_ok=True)
    train, validation, test, fields, quarantine = _prepare_clean_manifests(repo, lock, manifests)
    validation_probe = sorted(
        validation, key=lambda row: stable_hash("stage9-validation-probe-v1:" + row["pair_id"])
    )[:VALIDATION_PROBE_SIZE]
    write_csv(paths["train_manifest"], fields, train)
    write_csv(paths["validation_manifest"], fields, validation)
    write_csv(paths["validation_probe"], fields, validation_probe)
    write_csv(
        paths["quarantine"],
        ("pair_id", "original_split", "reason", "shared_sha256"), quarantine,
    )
    counts = {
        "stage7_train": len(manifests["train"][1]),
        "stage9_train_after_quarantine": len(train),
        "stage7_validation": len(manifests["validation"][1]),
        "stage9_validation_after_quarantine": len(validation),
        "validation_probe": len(validation_probe),
        "locked_test": len(test),
    }
    protocol = training_protocol(repo, lock, counts, len(quarantine))
    create_or_validate(paths["experiment"], protocol, "Stage 9 experiment protocol")
    _prepare_runtime(repo, paths)
    _make_preview(repo, paths, train)
    print("Stage 9 prepared:", paths["root"])
    print("Training pairs:", len(train))
    print("Validation pairs:", len(validation), "(probe:", len(validation_probe), ")")
    print("Locked test pairs:", len(test))
    print("Quarantined shared-image pairs:", len(quarantine))
    print("Inspect training ground truth and red masks:", paths["preview"])
    print("Next: python stage9_textflux.py reference-audit")


def _load_prepared(repo: Path) -> tuple[dict, list[dict], list[dict]]:
    paths = stage_paths(repo)
    if not paths["experiment"].is_file():
        raise FileNotFoundError("Stage 9 is not prepared. Run: python stage9_textflux.py prepare")
    protocol = json.loads(paths["experiment"].read_text(encoding="utf-8"))
    _fields, train = read_csv(paths["train_manifest"])
    _fields, validation = read_csv(paths["validation_probe"])
    return protocol, train, validation


def _check_gpu_environment() -> None:
    if Path(sys.prefix).name != CONDA_ENV_NAME:
        raise RuntimeError(f"Activate {CONDA_ENV_NAME}; current Python: {sys.executable}")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is missing from arabic_textflux.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is visible. Submit sbatch_my_script9.slurm.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Stage 9 requires an NVIDIA GPU with BF16 support.")
    free, total = torch.cuda.mem_get_info()
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print(f"CUDA memory at start: {free / 2**30:.1f}/{total / 2**30:.1f} GiB free", flush=True)
    if total < 40 * 2**30:
        raise RuntimeError("Stage 9 training requires a GPU with at least 40 GiB memory.")


def _training_command(repo: Path, output: Path, steps: int, smoke: bool) -> list[str]:
    paths = stage_paths(repo)
    command = [
        sys.executable, "-m", "accelerate.commands.launch",
        "--config_file", str(paths["runtime"] / "accelerate_stage9.yaml"),
        str(paths["runtime"] / "train_lora_stage9.py"),
        "--pretrained_model_name_or_path", MODEL_ID,
        "--pretrained_inpaint_model_name_or_path", MODEL_ID,
        "--pretrained_lora_path", str(repo / BASELINE_CHECKPOINT_DIR),
        "--instance_data_dir", str(paths["prepared"]),
        "--output_dir", str(output),
        "--mixed_precision", "bf16",
        "--train_batch_size", "1",
        "--guidance_scale", "1",
        "--gradient_accumulation_steps", str(GRADIENT_ACCUMULATION),
        "--gradient_checkpointing",
        "--optimizer", "AdamW",
        "--learning_rate", str(LEARNING_RATE),
        "--lr_scheduler", "constant",
        "--lr_warmup_steps", "0",
        "--max_train_steps", str(steps),
        "--seed", str(TRAIN_SEED),
        "--max_sequence_length", "512",
        "--checkpointing_steps", "1" if smoke else str(CHECKPOINT_EVERY),
        "--checkpoints_total_limit", "2" if smoke else "4",
        "--allow_tf32", "--train_base_model", "--train_lora",
        "--lora_rank", str(LORA_RANK), "--report_to", "none",
    ]
    checkpoints = list(output.glob("checkpoint-*")) if output.is_dir() else []
    if checkpoints and not smoke:
        command.extend(("--resume_from_checkpoint", "latest"))
    return command


def train(repo: Path, smoke: bool) -> None:
    protocol, train_rows, _validation = _load_prepared(repo)
    paths = stage_paths(repo)
    _check_gpu_environment()
    for module in ("accelerate", "deepspeed", "diffusers", "transformers", "peft"):
        try:
            importlib.import_module(module)
        except ImportError as exc:
            raise RuntimeError(f"Training dependency missing in arabic_textflux: {module}") from exc
    output = paths["smoke_training"] if smoke else paths["training"]
    final = output / "pytorch_lora_weights.safetensors"
    steps = 2 if smoke else int(protocol["max_train_steps"])
    if final.is_file():
        print("Training output already complete; keeping:", final)
        return
    output.mkdir(parents=True, exist_ok=True)
    command = _training_command(repo, output, steps, smoke)
    env = os.environ.copy()
    python_paths = [str(paths["runtime"]), str(repo)]
    if (repo / "diffusers/src").is_dir():
        python_paths.insert(0, str(repo / "diffusers/src"))
    if env.get("PYTHONPATH"):
        python_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    env["STAGE9_REPO_ROOT"] = str(repo)
    env["STAGE9_DATASET_MANIFEST"] = str(paths["train_manifest"])
    env["STAGE9_FONT_PATH"] = str(repo / FONT_FILE)
    env["STAGE9_RESOLUTIONS"] = str(TRAIN_RESOLUTION)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["TOKENIZERS_PARALLELISM"] = "false"
    write_json(output / "launch.json", {
        "started_utc": utc_now(), "smoke": smoke, "steps": steps,
        "train_pairs": len(train_rows), "command": command,
        "protocol_sha256": sha256_file(paths["experiment"]),
    })
    print("Launching", "two-step smoke training" if smoke else "full Stage 9 training", flush=True)
    result = subprocess.run(command, cwd=repo, env=env)
    if result.returncode:
        raise RuntimeError(f"TextFlux LoRA training exited with code {result.returncode}.")
    if not final.is_file():
        raise RuntimeError(f"Trainer exited successfully but did not save {final}")
    receipt = {
        "schema": "textflux-arabic-stage9-training-receipt-v1",
        "smoke": smoke, "finished_utc": utc_now(), "steps": steps,
        "checkpoint": relative(repo, final), "checkpoint_sha256": sha256_file(final),
        "experiment_sha256": sha256_file(paths["experiment"]),
    }
    write_json(output / "training_complete.json", receipt)
    if not smoke:
        write_json(paths["training_receipt"], receipt)
    print("Training complete:", final)


def final_checkpoint(repo: Path) -> Path:
    checkpoint = stage_paths(repo)["training"] / "pytorch_lora_weights.safetensors"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Stage 9 final checkpoint does not exist: {checkpoint}\n"
            "Run the full STAGE9_MODE=train job first."
        )
    return checkpoint


def _eval_root(repo: Path, split: str) -> Path:
    return stage_paths(repo)["root"] / ("validation_evaluation" if split == "validation" else "test_evaluation")


def _eval_source_manifest(repo: Path, split: str) -> Path:
    return (
        stage_paths(repo)["validation_probe"]
        if split == "validation"
        else repo / STAGE7_PREPARED / TEST_MANIFEST
    )


def _materialize_eval_proxy(repo: Path, split: str, checkpoint: Path) -> tuple[Path, list[dict]]:
    root = _eval_root(repo, split)
    proxy = root / "_stage7_proxy" / "prepared"
    proxy.mkdir(parents=True, exist_ok=True)
    fields, rows = read_csv(_eval_source_manifest(repo, split))
    proxy_rows = []
    for original in rows:
        row = dict(original)
        row["official_split"] = "eval"
        row["research_split"] = "test"
        proxy_rows.append(row)
    manifest_name = f"{split}_proxy.csv"
    write_csv(proxy / manifest_name, fields, proxy_rows)
    original_lock = json.loads(
        (repo / STAGE7_PREPARED / "dataset_lock.json").read_text(encoding="utf-8")
    )
    lock = {
        "schema": "textflux-arabic-stage7-lock-v1-stage9-proxy",
        "dataset": original_lock.get("dataset", "STIPLAR Arabic"),
        "fingerprint_sha256": original_lock.get("fingerprint_sha256"),
        "core_test_size": len(proxy_rows),
    }
    write_json(proxy / "dataset_lock.json", lock)
    write_json(proxy / "audit_summary.json", {"errors": 0, "ready_to_lock": True})
    atomic_text(proxy / "stage7_summary.txt", "PASS: the Arabic dataset (Stage 9 evaluator proxy).\n")

    engine_source = (repo / ENGINE_FILE).read_text(encoding="utf-8")
    marker = "weights/textflux-lora-beta"
    if marker not in engine_source:
        raise RuntimeError(f"{ENGINE_FILE} does not contain the expected baseline LoRA path.")
    checkpoint_dir = checkpoint.parent.resolve().as_posix()
    adapted_source = (
        "# Stage 9 adapted evaluator; original baseline marker: weights/textflux-lora-beta\n"
        + engine_source.replace(marker, checkpoint_dir)
    )
    runtime = root / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    adapted_engine = runtime / "run_inference_stage9.py"
    if adapted_engine.is_file() and adapted_engine.read_text(encoding="utf-8") != adapted_source:
        raise RuntimeError(
            f"Checkpoint/engine changed after evaluation began: {adapted_engine}\n"
            "Preserve results and start a new Stage 9 experiment folder."
        )
    atomic_text(adapted_engine, adapted_source)
    write_json(root / "stage9_evaluation_spec.json", {
        "split": split, "pairs": len(proxy_rows),
        "checkpoint": relative(repo, checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "source_manifest": relative(repo, _eval_source_manifest(repo, split)),
        "source_manifest_sha256": sha256_file(_eval_source_manifest(repo, split)),
        "stage8_protocol_reused": True,
    })
    return proxy / manifest_name, proxy_rows


def _configured_stage8(repo: Path, split: str):
    checkpoint = final_checkpoint(repo)
    proxy_manifest, _rows = _materialize_eval_proxy(repo, split, checkpoint)
    import stage8_textflux as s8

    root = _eval_root(repo, split)
    proxy_prepared = proxy_manifest.parent
    s8.STAGE7_PREPARED = Path(relative(repo, proxy_prepared))
    s8.STAGE7_MANIFEST = proxy_manifest.name
    s8.STAGE8_DIR = Path(relative(repo, root))
    s8.ENGINE_FILE = Path(relative(repo, root / "runtime" / "run_inference_stage9.py"))
    s8.CHECKPOINT_FILE = Path(relative(repo, checkpoint))
    return s8


def evaluate_gpu(repo: Path, split: str, limit: int | None) -> None:
    _load_prepared(repo)
    _check_gpu_environment()
    s8 = _configured_stage8(repo, split)
    paths, lock, rows = s8.prepare(repo)
    requested = limit
    if requested is None:
        requested = len(rows)
    if requested < 1 or requested > len(rows):
        raise ValueError(f"Evaluation limit must be 1..{len(rows)}")
    s8.run_gpu(repo, paths, rows, requested, True)
    s8.make_report(repo, paths, lock, rows)
    print(f"Stage 9 {split} generation finished for requested {requested}/{len(rows)} pairs.")


def _ocr_python(repo: Path) -> Path:
    candidates = [
        repo / "stage4_evaluation/ocr_runtime/bin/python",
        repo / STAGE8_ROOT / "ocr_runtime/bin/python",
    ]
    for python in candidates:
        if python.is_file():
            return python
    environment = stage_paths(repo)["root"] / "ocr_runtime"
    python = environment / "bin/python"
    if not python.is_file():
        print("Creating Stage 9 CPU OCR environment (one time only)...", flush=True)
        venv.EnvBuilder(with_pip=True).create(environment)
    ready = environment / "ocr_packages_ready.json"
    if not ready.is_file():
        command = [
            str(python), "-m", "pip", "install", "--prefer-binary",
            "paddlepaddle>=3,<4", "paddleocr==3.6.0", "Pillow",
        ]
        if subprocess.run(command, cwd=repo).returncode:
            raise RuntimeError("Could not install the isolated Arabic OCR evaluator.")
        write_json(ready, {"paddleocr": "3.6.0", "model": OCR_MODEL})
    return python


def _run_ocr_child(repo: Path, arguments: list[str], log: Path) -> None:
    python = _ocr_python(repo)
    env = os.environ.copy()
    env["PADDLE_PDX_MODEL_SOURCE"] = "BOS"
    env["PYTHONUNBUFFERED"] = "1"
    with log.open("a", encoding="utf-8") as stream:
        stream.write("\n=== " + utc_now() + " ===\n")
        process = subprocess.Popen(
            [str(python), "-u", str(repo / "stage9_textflux.py"), *arguments],
            cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace", bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            stream.write(line)
            stream.flush()
        code = process.wait()
    if code:
        tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-50:])
        raise RuntimeError(f"Arabic OCR worker exited with code {code}.\nLast log lines:\n{tail}")


def auto_evaluate(repo: Path, split: str) -> None:
    s8 = _configured_stage8(repo, split)
    paths, lock, rows = s8.prepare(repo)
    complete = sum(s8.output_complete(s8.expected_output_folder(paths, row["pair_id"])) for row in rows)
    if complete == 0:
        raise RuntimeError(f"No Stage 9 {split} generations exist.")
    log = _eval_root(repo, split) / "stage9_automatic_evaluation.log"
    _run_ocr_child(repo, ["_ocr-eval-worker", "--split", split], log)
    s8 = _configured_stage8(repo, split)
    paths = s8.stage_paths(repo)
    lock, _audit, rows = s8.load_locked_stage7(repo)
    s8.make_report(repo, paths, lock, rows)
    source = paths["metrics"]
    destination = _eval_root(repo, split) / (
        "validation_metrics.json" if split == "validation" else "adapted_metrics.json"
    )
    shutil.copyfile(source, destination)
    print(f"Stage 9 {split} automatic metrics:", destination)


def ocr_eval_worker(repo: Path, split: str) -> None:
    s8 = _configured_stage8(repo, split)
    s8.ocr_worker(repo)


def reference_audit(repo: Path) -> None:
    _load_prepared(repo)
    paths = stage_paths(repo)
    log = paths["root"] / "reference_ocr_audit.log"
    _run_ocr_child(repo, ["_reference-ocr-worker"], log)
    print("Reference OCR audit:", paths["reference_metrics"])


def reference_ocr_worker(repo: Path) -> None:
    from paddleocr import PaddleOCR
    import stage8_textflux as s8

    paths = stage_paths(repo)
    _fields, rows = read_csv(repo / STAGE7_PREPARED / TEST_MANIFEST)
    ocr = PaddleOCR(
        lang="ar", ocr_version=OCR_VERSION, device="cpu",
        enable_mkldnn=False, enable_hpi=False, cpu_threads=4,
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name=OCR_MODEL,
        use_doc_orientation_classify=False, use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    output = []
    total_errors = total_chars = exact = detected = 0
    for index, row in enumerate(rows, 1):
        target = s8.normalized_text(row["target_text"])
        image = repo_path(repo, row["target_crop"])
        prediction, confidence, candidates = s8.choose_ocr_text(ocr.predict(str(image)))
        errors = s8.edit_distance(target, prediction)
        is_exact = prediction == target
        exact += is_exact
        detected += bool(prediction)
        total_errors += errors
        total_chars += len(target)
        output.append({
            "pair_id": row["pair_id"], "target_text": target,
            "reference_path": relative(repo, image), "ocr_prediction": prediction,
            "ocr_confidence": "" if confidence is None else confidence,
            "exact_match": "yes" if is_exact else "no",
            "character_errors": errors, "target_characters": len(target),
            "candidates_json": json.dumps(candidates, ensure_ascii=False),
        })
        print(f"REFERENCE {index}/{len(rows)} {row['pair_id']}: {prediction!r}", flush=True)
    fields = (
        "pair_id", "target_text", "reference_path", "ocr_prediction",
        "ocr_confidence", "exact_match", "character_errors",
        "target_characters", "candidates_json",
    )
    write_csv(paths["reference_csv"], fields, output)
    write_json(paths["reference_metrics"], {
        "schema": "textflux-arabic-stage9-reference-ocr-audit-v1",
        "pairs": len(rows), "ocr_model": OCR_MODEL,
        "exact_matches": exact, "exact_match_fraction": round(exact / len(rows), 6),
        "detected": detected, "no_detection": len(rows) - detected,
        "character_error_rate": round(total_errors / total_chars, 6),
        "interpretation": (
            "OCR on real target references estimates evaluator ceiling; it is not a model score."
        ),
    })


def _metrics(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def report(repo: Path) -> None:
    protocol, train_rows, validation_rows = _load_prepared(repo)
    paths = stage_paths(repo)
    baseline = _metrics(repo / STAGE8_ROOT / "baseline_metrics.json")
    reference = _metrics(paths["reference_metrics"])
    validation = _metrics(_eval_root(repo, "validation") / "validation_metrics.json")
    adapted = _metrics(_eval_root(repo, "test") / "adapted_metrics.json")
    checkpoint = paths["training"] / "pytorch_lora_weights.safetensors"
    def metrics_complete(value: dict | None, expected: int) -> bool:
        return bool(
            value
            and value.get("locked_pairs") == expected
            and value.get("generated") == expected
            and value.get("automatically_evaluated") == expected
            and value.get("failed") == 0
        )

    validation_complete = metrics_complete(validation, len(validation_rows))
    baseline_complete = metrics_complete(baseline, 200)
    adapted_complete = metrics_complete(adapted, 200)
    comparison = {
        "schema": "textflux-arabic-stage9-comparison-v1",
        "architecture_changed": False,
        "training_complete": checkpoint.is_file(),
        "checkpoint_sha256": sha256_file(checkpoint) if checkpoint.is_file() else None,
        "training_pairs": len(train_rows),
        "validation_probe_pairs": len(validation_rows),
        "reference_ocr": reference,
        "validation": validation,
        "validation_complete": validation_complete,
        "baseline_test": baseline,
        "baseline_complete": baseline_complete,
        "adapted_test": adapted,
        "adapted_complete": adapted_complete,
        "deltas_adapted_minus_baseline": None,
    }
    if baseline_complete and adapted_complete:
        comparison["deltas_adapted_minus_baseline"] = {
            "exact_match_fraction": round(
                adapted["exact_match_fraction"] - baseline["exact_match_fraction"], 6
            ),
            "readable_proxy_fraction": round(
                adapted["readable_proxy_fraction"] - baseline["readable_proxy_fraction"], 6
            ),
            "character_error_rate": round(
                adapted["character_error_rate_including_no_detection"]
                - baseline["character_error_rate_including_no_detection"], 6
            ),
            "no_arabic_detection": adapted["no_arabic_detection"] - baseline["no_arabic_detection"],
        }
    write_json(paths["comparison"], comparison)

    lines = [
        "Stage 9 TextFlux Arabic LoRA adaptation",
        "Architecture: unchanged FLUX.1-Fill/TextFlux; official rank-128 LoRA modules only.",
        f"Training: {len(train_rows)} clean Stage 7 pairs; seed={TRAIN_SEED}; "
        f"steps={MAX_TRAIN_STEPS}; AdamW lr={LEARNING_RATE}; resolution={TRAIN_RESOLUTION}.",
        f"Validation probe: {len(validation_rows)} pairs. Locked test: 200 pairs.",
        "Test inference is identical to Stage 8: seed=42, 50 steps, guidance=30, context v3.",
        "No manual CSV is required.", "",
    ]
    if reference:
        lines.append(
            f"Reference OCR ceiling check: exact {reference['exact_matches']}/{reference['pairs']}; "
            f"CER={reference['character_error_rate']}; no detection={reference['no_detection']}."
        )
    else:
        lines.append("Reference OCR audit: NOT RUN.")
    if not checkpoint.is_file():
        lines.append("INCOMPLETE: the full Stage 9 LoRA checkpoint has not been trained.")
    elif not validation_complete:
        lines.append("INCOMPLETE: validation generation/OCR has not been completed.")
    elif not adapted_complete:
        lines.append("INCOMPLETE: adapted locked-test generation/OCR has not been completed.")
    elif not baseline_complete:
        lines.append("INCOMPLETE: Stage 8 baseline_metrics.json is missing.")
    else:
        lines.extend((
            "",
            "Locked 200-pair test comparison:",
            f"  OCR exact: baseline {baseline['exact_matches']}/200; adapted {adapted['exact_matches']}/200",
            f"  OCR readable: baseline {baseline['readable_proxy']}/200; adapted {adapted['readable_proxy']}/200",
            "  CER: baseline " + str(baseline["character_error_rate_including_no_detection"])
            + "; adapted " + str(adapted["character_error_rate_including_no_detection"]),
            f"  No OCR detection: baseline {baseline['no_arabic_detection']}; "
            f"adapted {adapted['no_arabic_detection']}",
            "",
            "COMPLETE: Stage 9 trained and evaluated the Arabic LoRA under the locked protocol.",
            "Interpret improvement only when exact/readability rise and CER/no-detection fall. "
            "OCR remains a proxy; dot/join correctness still needs a small expert spot check.",
        ))
    atomic_text(paths["summary"], "\n".join(lines) + "\n")
    print("\n".join(lines))
    print("Saved:", paths["summary"])
    print("Comparison JSON:", paths["comparison"])


def status(repo: Path) -> None:
    paths = stage_paths(repo)
    print("Stage 9 folder:", paths["root"])
    print("Prepared:", paths["experiment"].is_file())
    print("Reference audit:", paths["reference_metrics"].is_file())
    print("Smoke checkpoint:", (paths["smoke_training"] / "pytorch_lora_weights.safetensors").is_file())
    print("Full checkpoint:", (paths["training"] / "pytorch_lora_weights.safetensors").is_file())
    print("Validation metrics:", (_eval_root(repo, "validation") / "validation_metrics.json").is_file())
    print("Test metrics:", (_eval_root(repo, "test") / "adapted_metrics.json").is_file())
    print("Summary:", paths["summary"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 9 Arabic TextFlux LoRA adaptation")
    parser.add_argument(
        "action", nargs="?", default="status",
        choices=(
            "status", "prepare", "reference-audit", "train", "evaluate-gpu",
            "auto-evaluate", "report", "_ocr-eval-worker", "_reference-ocr-worker",
        ),
    )
    parser.add_argument("--smoke", action="store_true", help="train two steps in an isolated smoke folder")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--limit", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    repo = Path.cwd().resolve()
    try:
        if args.action == "status":
            status(repo)
        elif args.action == "prepare":
            prepare(repo)
        elif args.action == "reference-audit":
            reference_audit(repo)
        elif args.action == "train":
            train(repo, args.smoke)
        elif args.action == "evaluate-gpu":
            evaluate_gpu(repo, args.split, args.limit)
        elif args.action == "auto-evaluate":
            auto_evaluate(repo, args.split)
        elif args.action == "report":
            report(repo)
        elif args.action == "_ocr-eval-worker":
            ocr_eval_worker(repo, args.split)
        elif args.action == "_reference-ocr-worker":
            reference_ocr_worker(repo)
    except Exception:
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()