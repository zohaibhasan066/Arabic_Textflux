#!/usr/bin/env python3
"""Evaluate saved Stage 8/9 outputs; no TextFlux generation or training.

python stage13_textflux.py setup    # once on an internet-connected node
python stage13_textflux.py run      # CPU or one GPU; resumable
python stage13_textflux.py report

TAS calls STELLAR's pinned, unmodified released functions. Pixel scores
are standard scikit-image SSIM/PSNR, NOT the release's mislabeled MS-SSIM.
All scores compare normalized local word crops, not whole-scene fidelity.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
import urllib.request
import venv

VERSION = "textflux-stage13-appearance-v1"
STELLAR_REV = "a593606f24793254f7de5ba780818535f1a4887b"
HF_REV = "28213fdbec117d74ff1e3e9c97ea3155bad3ba6a"
FONT_URL = "https://raw.githubusercontent.com/notofonts/noto-fonts/main/hinted/ttf/NotoSansArabic/NotoSansArabic-Regular.ttf"
FONT_HASH = "ceea25b464a656dc3b26849bab9356740401af62aedf1bfa8b7f0d9b75925b1b"
SOURCE_FILES = ("evaluation/evaluation.py", "evaluation/utils.py",
                "prestyle/trainer.py", "prestyle/model.py", "prestyle/extractors.py")
METRICS = ("ssim", "psnr_db", "lpips", "tas", "tas_color", "tas_font", "tas_background")
REQUIREMENTS = ["numpy==1.26.4", "scipy==1.13.1", "Pillow>=10.2,<12",
                "tifffile==2024.8.30", "imageio==2.35.1", "networkx==3.3",
                "scikit-image==0.24.0", "lpips==0.1.4", "piq==0.8.0",
                "timm==0.9.16", "einops==0.8.0", "pygame==2.6.1",
                "opencv-python-headless==4.10.0.84", "omegaconf==2.3.0",
                "pytorch-lightning==1.9.5", "torchmetrics==1.0.3",
                "pytorch-fid==0.3.0", "huggingface-hub>=0.23,<1",
                "setuptools<81"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".partial")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def resolve(repo, value):
    p = Path(value)
    return p if p.is_absolute() else repo / p


def bootstrap_environment(args):
    """Use a separate venv; preserve the user's installed torch/torchvision."""
    env = args.output / "runtime" / "venv"
    if Path(sys.prefix).resolve() == env.resolve():
        return
    if args.action == "setup":
        import torch
        import torchvision
        print(f"Reusing torch {torch.__version__}, torchvision {torchvision.__version__}", flush=True)
        if not (env / "bin/python").exists():
            venv.EnvBuilder(with_pip=True, system_site_packages=True).create(env)
        constraints = args.output / "runtime" / "torch_constraints.txt"
        constraints.write_text(f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\n")
        subprocess.run([str(env / "bin/python"), "-m", "pip", "install", "--disable-pip-version-check",
                        "-c", str(constraints), *REQUIREMENTS], check=True)
    if not (env / "bin/python").is_file():
        raise RuntimeError("Run setup first in arabic_textflux: python stage13_textflux.py setup")
    os.execv(str(env / "bin/python"), [str(env / "bin/python"), str(Path(__file__).resolve()), *sys.argv[1:]])


def download(url, path, expected=None):
    path = Path(path)
    if path.is_file() and (not expected or sha(path) == expected):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": VERSION})
            with urllib.request.urlopen(req, timeout=60) as src, tmp.open("wb") as dst:
                while True:
                    block = src.read(1024 * 1024)
                    if not block:
                        break
                    dst.write(block)
            if expected and sha(tmp) != expected:
                raise RuntimeError(f"Checksum mismatch for {url}")
            tmp.replace(path)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def metric_environment(args):
    cache = args.output / "runtime" / "torch_cache"
    os.environ["TORCH_HOME"] = str(cache)
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def setup_assets(args):
    from huggingface_hub import hf_hub_download
    import lpips
    root = args.output / "runtime"
    upstream = root / "stellar"
    for name in (*SOURCE_FILES, "LICENSE"):
        download(f"https://raw.githubusercontent.com/yongchoooon/stellar/{STELLAR_REV}/{name}", upstream / name)
    font = root / "NotoSansArabic-Regular.ttf"
    download(FONT_URL, font, FONT_HASH)
    checkpoint = Path(hf_hub_download(repo_id="yongchoooon/STIPLAR", repo_type="dataset",
                      filename="weights/style_encoder_ar.ckpt", revision=HF_REV,
                      cache_dir=str(root / "hf_cache")))
    # Download both the pretrained AlexNet backbone and calibrated LPIPS weights now.
    lpips.LPIPS(net="alex", version="0.1").eval().cpu()
    assets = {"stellar_revision": STELLAR_REV, "checkpoint_revision": HF_REV,
              "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": sha(checkpoint),
              "font": str(font.resolve()), "font_sha256": sha(font),
              "upstream": str(upstream.resolve()),
              "sources_sha256": {name: sha(upstream / name) for name in SOURCE_FILES},
              "lpips_net": "alex", "lpips_version": "0.1"}
    write_json(root / "assets.json", assets)
    print("Setup complete. Metric weights are cached; no FLUX weights were loaded.", flush=True)


def device_for(args):
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Use --device cpu or a GPU allocation.")
    return "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_tas(args, device):
    import torch
    from PIL import features
    assets_file = args.output / "runtime/assets.json"
    if not assets_file.is_file():
        raise RuntimeError("TAS assets missing. Run setup on an internet-connected node first.")
    assets = read_json(assets_file)
    upstream = Path(assets["upstream"])
    for name, digest in assets["sources_sha256"].items():
        if sha(upstream / name) != digest:
            raise RuntimeError(f"Upstream TAS file changed: {name}; restore the pinned copy.")
    if sha(assets["checkpoint"]) != assets["checkpoint_sha256"] or sha(assets["font"]) != assets["font_sha256"]:
        raise RuntimeError("TAS checkpoint/font bytes changed since setup.")
    if not features.check("raqm"):
        raise RuntimeError("Pillow lacks RAQM, which is required for the Arabic font template.")
    sys.path[:0] = [str(upstream / "prestyle"), str(upstream / "evaluation")]
    # Avoid collisions with the TextFlux repository's utils/model modules.
    import_file("utils", upstream / "evaluation/utils.py")
    import_file("extractors", upstream / "prestyle/extractors.py")
    import_file("model", upstream / "prestyle/model.py")
    trainer = import_file("trainer", upstream / "prestyle/trainer.py")
    evaluator = import_file("stage13_official_tas", upstream / "evaluation/evaluation.py")
    # This is the official, pinned publisher checkpoint. Load the checkpoint
    # state directly to avoid Lightning 1.x / torch 2.6 weights_only defaults.
    checkpoint = torch.load(assets["checkpoint"], map_location="cpu", weights_only=False)
    model = trainer.StyleNet(**checkpoint.get("hyper_parameters", {}))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    del checkpoint
    evaluator.MODEL = model.eval().requires_grad_(False).to(device)
    evaluator.DEVICE = torch.device(device)
    return evaluator, assets


def validate_rows(args):
    rows = read_csv(args.pairwise)
    if len(rows) != 200 or len({r["pair_id"] for r in rows}) != 200:
        raise ValueError("Expected exactly 200 unique locked Stage 10 pairs.")
    required = {"pair_id", "cluster_id", "source_crop", "target_crop", "target_text",
                "source_sha256", "target_sha256"}
    if not required.issubset(rows[0]):
        raise ValueError(f"Pairwise CSV missing fields: {sorted(required - set(rows[0]))}")
    core_path = args.repo / "stage7_arabic_dataset/prepared/test_core_200.csv"
    core = read_csv(core_path)
    by_id = {r["pair_id"]: r for r in core}
    if set(by_id) != {r["pair_id"] for r in rows} or len(core) != 200:
        raise ValueError("Stage 10 pair IDs do not match the locked Stage 7 core test.")
    for r in rows:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", r["pair_id"]) or not r["cluster_id"]:
            raise ValueError("Unsafe pair ID or blank cluster ID.")
        for key in ("source_sha256", "target_sha256", "target_text"):
            if r[key] != by_id[r["pair_id"]][key]:
                raise ValueError(f"Locked core and Stage 10 disagree: {r['pair_id']} / {key}")
    return rows


def checked_metadata(path):
    meta = read_json(path)
    for key in ("context_bbox_full_scene", "source_bbox", "full_scene_size", "context_content_bbox", "input_size"):
        if key not in meta:
            raise ValueError(f"Missing {key} in {path}; expected context protocol v3 outputs.")
    box = meta["source_bbox"]
    ctx = meta["context_bbox_full_scene"]
    if not (ctx[0] <= box[0] < box[2] <= ctx[2] and ctx[1] <= box[1] < box[3] <= ctx[3]):
        raise ValueError(f"Source box is outside its saved context: {path}")
    return meta


def mapped_word_crop(image, meta):
    """Unpadded source-box crop from raw, uncomposited generated context."""
    ctx = meta["context_bbox_full_scene"]
    box = meta["source_bbox"]
    sx, sy = image.width / (ctx[2] - ctx[0]), image.height / (ctx[3] - ctx[1])
    local = ((box[0] - ctx[0]) * sx, (box[1] - ctx[1]) * sy,
             (box[2] - ctx[0]) * sx, (box[3] - ctx[1]) * sy)
    return image.crop(local)


def pixel_scores(first, second):
    import numpy as np
    from skimage.metrics import structural_similarity, peak_signal_noise_ratio
    x, y = np.asarray(first, dtype=np.float64) / 255., np.asarray(second, dtype=np.float64) / 255.
    score = structural_similarity(x, y, channel_axis=2, data_range=1.,
            gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
    psnr = math.inf if np.array_equal(x, y) else float(peak_signal_noise_ratio(x, y, data_range=1.))
    # JSON uses the string Infinity for exact matches; never cap PSNR silently.
    return {"ssim": float(score), "psnr_db": psnr if math.isfinite(psnr) else "Infinity"}


def prepare_pair(args, row):
    from PIL import Image
    pid = row["pair_id"]
    paths = {"source": resolve(args.repo, row["source_crop"]),
             "target": resolve(args.repo, row["target_crop"])}
    for ref in ("source", "target"):
        if sha(paths[ref]) != row[ref + "_sha256"]:
            raise ValueError(f"Locked {ref} crop changed for {pid}")
    metas = {}
    for name, root in (("baseline", args.baseline), ("adapted", args.adapted)):
        paths[name] = root / "outputs" / pid / "seed_42/generated_context.png"
        paths[name + "_metadata"] = root / "inputs" / pid / "input.json"
        metas[name] = checked_metadata(paths[name + "_metadata"])
    for key in ("context_bbox_full_scene", "source_bbox", "full_scene_size", "context_content_bbox", "input_size", "full_scene_sha256"):
        if metas["baseline"][key] != metas["adapted"][key]:
            raise ValueError(f"Baseline/adapted geometry differs for {pid}: {key}")
    for name, meta in metas.items():
        for key, expected in (("source_crop_sha256", row["source_sha256"]),
                              ("target_reference_sha256", row["target_sha256"])):
            if meta.get(key) != expected:
                raise ValueError(f"{pid}/{name}: metadata does not describe the locked pair ({key}).")
    fingerprints = {name: sha(path) for name, path in paths.items()}
    pair_dir = args.output / "prepared" / pid
    pair_dir.mkdir(parents=True, exist_ok=True)
    prepared = {}
    for name in ("source", "target", "baseline", "adapted"):
        with Image.open(paths[name]) as opened:
            image = opened.convert("RGB")
            if name in metas:
                image = mapped_word_crop(image, metas[name])
            if min(image.size) < 2:
                raise ValueError(f"Empty/tiny score crop: {pid}/{name}")
            image = image.resize((args.size, args.size), Image.Resampling.BICUBIC)
            destination = pair_dir / (name + ".png")
            image.save(destination)
            prepared[name] = destination
    return prepared, fingerprints


def protocol(args, assets):
    from importlib.metadata import version
    return {"schema": VERSION, "script_sha256": sha(__file__), "pairwise_sha256": sha(args.pairwise),
            "core_sha256": sha(args.repo / "stage7_arabic_dataset/prepared/test_core_200.csv"),
            "baseline": str(args.baseline), "adapted": str(args.adapted),
            "crop": "unpadded source annotation bbox from raw generated_context; no full-scene compositing",
            "resize": f"all crops independently resized to {args.size}x{args.size} RGB bicubic; no registration",
            "references": ["target", "source"], "main_reference": "target",
            "reference_caveat": "Target crop can depict a different location; source text differs from target. Pixel/perceptual scores are descriptive normalized-crop similarities, not aligned reconstruction accuracy.",
            "ssim": "skimage RGB Gaussian sigma=1.5, window=11, population covariance, data_range=1",
            "psnr": "skimage RGB data_range=1; per-image PSNR then mean; perfect matches are infinite",
            "lpips": "official lpips 0.1 AlexNet, input [-1,1]",
            "torch_cached_weights": {str(p.relative_to(args.output / 'runtime/torch_cache')): sha(p)
                 for p in (args.output / 'runtime/torch_cache').rglob('*') if p.is_file()},
            "tas": "pinned released STELLAR calculate_metrics_for_images; 128-square internal preprocessing; not replaced by cosine similarity",
            "tas_caveat": "Released TAS code including its background calculation is unchanged; records its code-defined score, not a claim of reproducing paper numbers.",
            "tas_assets": assets, "device": args.actual_device,
            "versions": {p: version(p) for p in ("torch", "torchvision", "numpy", "Pillow", "scikit-image", "lpips", "piq", "pygame", "pytorch-lightning")}}


def run(args):
    import lpips
    import numpy as np
    import torch
    from PIL import Image
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    rows = validate_rows(args)
    args.actual_device = device_for(args)
    tas, assets = load_tas(args, args.actual_device)
    perceptual = lpips.LPIPS(net="alex", version="0.1").eval().requires_grad_(False).to(args.actual_device)
    current = protocol(args, assets)
    lock = args.output / "protocol.json"
    if lock.exists() and read_json(lock) != current:
        raise RuntimeError("Stage 13 protocol changed. Choose a fresh --output directory; previous scores were preserved.")
    write_json(lock, current)
    records = args.output / "records"
    records.mkdir(exist_ok=True)
    failures = []
    selected = rows[:args.limit] if args.limit else rows
    for index, row in enumerate(selected, 1):
        pid = row["pair_id"]
        destination = records / (pid + ".json")
        try:
            prepared, fingerprints = prepare_pair(args, row)
            if destination.is_file() and read_json(destination)["inputs_sha256"] == fingerprints:
                print(f"KEEP {index}/{len(selected)} {pid}", flush=True)
                continue
            tensors = {}
            images = {}
            for name, path in prepared.items():
                with Image.open(path) as img:
                    images[name] = img.convert("RGB").copy()
                array = np.asarray(images[name], dtype=np.float32).copy() / 127.5 - 1
                tensors[name] = torch.from_numpy(array).permute(2, 0, 1)[None].to(args.actual_device)
            scores = []
            for reference in ("target", "source"):
                for model in ("baseline", "adapted"):
                    result = {"pair_id": pid, "cluster_id": row["cluster_id"],
                              "reference": reference, "model": model}
                    result.update(pixel_scores(images[model], images[reference]))
                    with torch.inference_mode():
                        result["lpips"] = float(perceptual(tensors[model], tensors[reference]).item())
                        official = tas.calculate_metrics_for_images(str(prepared[model]), str(prepared[reference]),
                                             row["target_text"], assets["font"])
                    for out, key in (("tas", "tas_score"), ("tas_color", "s_color"),
                                     ("tas_font", "s_font"), ("tas_background", "s_bg")):
                        result[out] = float(official[key])
                    for key in METRICS:
                        if result[key] != "Infinity" and not math.isfinite(result[key]):
                            raise ValueError(f"Non-finite {key}; result rejected for {pid}")
                    scores.append(result)
            write_json(destination, {"inputs_sha256": fingerprints, "scores": scores})
            error_path = records / (pid + ".error.json")
            if error_path.exists():
                error_path.unlink()
            print(f"SCORED {index}/{len(selected)} {pid}", flush=True)
        except Exception as exc:
            failures.append(pid)
            write_json(records / (pid + ".error.json"), {"error": str(exc), "traceback": traceback.format_exc()})
            print(f"FAILED {pid}: {exc}", flush=True)
            if args.fail_fast:
                break
    report(args)
    if failures:
        raise RuntimeError(f"{len(failures)} pair(s) failed; see records/*.error.json. Rerun resumes completed scores.")


def report(args):
    import numpy as np
    rows = validate_rows(args)
    records = args.output / "records"
    scores = []
    for row in rows:
        path = records / (row["pair_id"] + ".json")
        if path.is_file():
            values = read_json(path)["scores"]
            if len(values) != 4 or {(v['reference'], v['model']) for v in values} != {(r,m) for r in ('source','target') for m in ('baseline','adapted')}:
                raise ValueError(f"Incomplete pair record: {path}")
            scores.extend(values)
    n = len(scores) // 4
    if not scores:
        raise RuntimeError("No complete Stage 13 scores exist yet.")
    write_csv(args.output / "per_pair_metrics.csv", scores)
    summary = []
    intervals = []
    for reference in ("target", "source"):
        subset = [v for v in scores if v["reference"] == reference]
        ids = sorted({v["pair_id"] for v in subset})
        lookup = {(v["pair_id"], v["model"]): v for v in subset}
        for model in ("baseline", "adapted"):
            line = {"reference": reference, "model": model, "pairs": n}
            for metric in METRICS:
                values = [lookup[(pid, model)][metric] for pid in ids]
                line[metric] = "Infinity" if "Infinity" in values else float(np.mean(values))
            summary.append(line)
        cluster_ids = sorted({lookup[(pid, "baseline")]["cluster_id"] for pid in ids})
        for metric in METRICS:
            pair_deltas = []
            for pid in ids:
                a, b = lookup[(pid, "adapted")][metric], lookup[(pid, "baseline")][metric]
                if "Infinity" in (a, b):
                    pair_deltas = []
                    break
                pair_deltas.append((lookup[(pid, "baseline")]["cluster_id"], a - b))
            line = {"reference": reference, "metric": metric, "clusters": len(cluster_ids)}
            if not pair_deltas:
                line["note"] = "Difference/CI undefined because at least one PSNR is infinite; inspect perfect-match records."
            else:
                rng = np.random.default_rng(args.seed)
                sums = np.array([sum(d for c,d in pair_deltas if c == k) for k in cluster_ids])
                counts = np.array([sum(c == k for c,d in pair_deltas) for k in cluster_ids])
                line["change_adapted_minus_baseline"] = sum(sums) / sum(counts)
                if len(cluster_ids) >= 2:
                    draws = []
                    for _ in range(args.resamples):
                        pick = rng.integers(0, len(cluster_ids), len(cluster_ids))
                        draws.append(sums[pick].sum() / counts[pick].sum())
                    line["cluster_ci95_low"], line["cluster_ci95_high"] = map(float, np.quantile(draws, [.025, .975]))
            intervals.append(line)
    write_csv(args.output / "overall_metrics.csv", summary)
    write_csv(args.output / "paired_cluster_intervals.csv", intervals)
    latex = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Reference & Method & LPIPS $\downarrow$ & TAS $\uparrow$ & SSIM $\uparrow$ & PSNR $\uparrow$ \\",
             r"\midrule"]
    for s in summary:
        psnr = r"$\infty$" if s['psnr_db'] == 'Infinity' else f"{s['psnr_db']:.3f}"
        label = "Released LoRA" if s['model'] == 'baseline' else "Arabic LoRA"
        latex.append(f"{s['reference'].capitalize()} & {label} & {s['lpips']:.4f} & {s['tas']:.4f} & {s['ssim']:.4f} & {psnr} " + r"\\")
    latex += [r"\bottomrule", r"\end{tabular}"]
    (args.output / "results_table.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")
    write_json(args.output / "metrics.json", {"schema": VERSION, "pairs": n, "expected_pairs": 200,
               "complete": n == 200, "overall": summary, "paired": intervals,
               "resamples": args.resamples, "bootstrap_seed": args.seed})
    lines = ["Stage 13 TextFlux appearance evaluation", f"Complete pairs: {n}/200",
             "References are reported separately; target is the designated primary reference.",
             "Normalized local crop comparisons; NOT full-scene reconstruction scores.", ""]
    for s in summary:
        lines.append(f"{s['reference']} / {s['model']}: SSIM={s['ssim']:.6f}; PSNR={s['psnr_db']}; LPIPS={s['lpips']:.6f}; TAS(released code)={s['tas']:.6f}")
    lines += ["", "COMPLETE" if n == 200 else "PARTIAL: smoke test or interrupted run; do not report as a 200-pair result.",
              "Pixel/perceptual scores are descriptive: independent target crops can be unaligned; source text differs.",
              "TAS uses the pinned released implementation and documented Noto Sans Arabic font.",
              "No model training, generation or OCR was repeated. Retain OCR and human results separately.",
              "Cluster intervals are exploratory and do not capture training-seed variation."]
    text = "\n".join(lines) + "\n"
    (args.output / "stage13_summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("setup", "run", "report", "check"), nargs="?", default="run")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, default=Path("stage13_appearance_evaluation"))
    parser.add_argument("--pairwise", type=Path, default=Path("stage10_arabic_analysis/tables/pairwise_comparison.csv"))
    parser.add_argument("--baseline", type=Path, default=Path("stage8_arabic_baseline_context"))
    parser.add_argument("--adapted", type=Path, default=Path("stage9_arabic_lora/test_evaluation"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--size", type=int, default=256, help="Fixed square metric size, not model generation size")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Smoke test count; all 200 if omitted")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    for key in ("output", "pairwise", "baseline", "adapted"):
        setattr(args, key, resolve(args.repo, getattr(args, key)).resolve())
    if args.size < 64 or args.resamples < 100 or args.threads < 1 or (args.limit is not None and not 1 <= args.limit <= 200):
        parser.error("size >=64, resamples >=100, threads >=1, limit in 1..200 required")
    args.output.mkdir(parents=True, exist_ok=True)
    metric_environment(args)
    if args.action == "check":
        rows = validate_rows(args)
        for r in rows:
            prepare_pair(args, r)
        print("All 200 references and paired context geometries verified; prepared crop files saved.")
        return
    bootstrap_environment(args)
    if args.action == "setup":
        setup_assets(args)
    elif args.action == "run":
        run(args)
    else:
        report(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        traceback.print_exc()
        print(f"Stage 13 stopped: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
