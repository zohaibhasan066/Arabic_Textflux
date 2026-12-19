"""Stage 10: read-only paired analysis of saved TextFlux Stage 8/9 outputs.

CPU only. No model imports, generation, OCR reruns, training, or required labels.
Dependencies: numpy, Pillow; matplotlib for PNG/PDF figures (optional).
Run from the TextFlux repository: python stage10_textflux.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import math
import os
import re
import sys
import traceback
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, features

VERSION = "textflux-stage10-paired-analysis-v1"
MODELS = ("baseline", "adapted")
METRICS = ("exact_match", "readable_proxy", "no_detection", "cer")
FLAGS = ("has_dot_letters", "has_lam_alef", "has_nonjoining_letter",
         "has_diacritics", "has_mixed_latin", "has_digits")
DEFAULT_OUT = "stage10_arabic_analysis"


def normalized(value):
    return unicodedata.normalize("NFC", " ".join(value.strip().split()))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def write_json(path, obj):
    write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows, fields=None):
    fields = fields or (list(rows[0]) if rows else [])
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    write_text(path, "\ufeff" + buffer.getvalue())


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        curr = [i]
        for j, y in enumerate(b, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = curr
    return prev[-1]


def alignment(a, b):
    """Deterministic minimum-edit alignment; ties: diagonal, delete, insert.

    These are OCR-string edits, never inferred visual dot/join annotations.
    """
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        dp[i][0] = i
    for j in range(len(b) + 1):
        dp[0][j] = j
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+(x != y))
    edits, i, j = [], len(a), len(b)
    while i or j:
        if i and j and dp[i][j] == dp[i-1][j-1] + (a[i-1] != b[j-1]):
            if a[i-1] != b[j-1]:
                edits.append(("substitution", a[i-1], b[j-1]))
            i, j = i-1, j-1
        elif i and dp[i][j] == dp[i-1][j] + 1:
            edits.append(("deletion", a[i-1], "")); i -= 1
        else:
            edits.append(("insertion", "", b[j-1])); j -= 1
    return list(reversed(edits))


def indexed(rows, label):
    result = {}
    for row in rows:
        key = row.get("pair_id", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in result:
            raise ValueError(f"Invalid or duplicate pair_id in {label}: {key!r}")
        result[key] = row
    return result


class Audit:
    def __init__(self, repo):
        self.repo, self.errors, self.warnings, self.files = repo, [], [], {}

    def error(self, message):
        self.errors.append(message)

    def warn(self, message):
        if message not in self.warnings:
            self.warnings.append(message)

    def track(self, path):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Required file missing: {path}")
        key = str(path.relative_to(self.repo)) if path.is_relative_to(self.repo) else str(path)
        if key not in self.files:
            self.files[key] = digest(path)
        return self.files[key]

    def json(self, path):
        self.track(path)
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))

    def csv(self, path):
        self.track(path)
        return read_csv(path)

    def verify(self, path, expected, label):
        actual = self.track(path)
        if not expected or expected != actual:
            self.error(f"{label}: recorded hash does not match {path}")
        return actual


def load_data(args, audit):
    repo = args.repo
    s7 = repo / "stage7_arabic_dataset/prepared"
    s9 = repo / "stage9_arabic_lora"
    roots = {"baseline": args.baseline, "adapted": args.adapted}
    lock = audit.json(s7 / "dataset_lock.json")
    manifest = indexed(audit.csv(s7 / "test_core_200.csv"), "Stage 7 core test")
    expected = lock.get("core_test_size")
    if expected != 200 or len(manifest) != expected:
        audit.error(f"Expected the locked 200-pair test; lock={expected}, rows={len(manifest)}")
    score_maps, runtimes, evaluators, experiments, summaries = {}, {}, {}, {}, {}
    for name, root in roots.items():
        score_maps[name] = indexed(audit.csv(root / "automatic_review.csv"), name)
        if set(score_maps[name]) != set(manifest):
            audit.error(f"{name}: OCR pair IDs do not match the entire locked test")
        runtimes[name] = audit.json(root / "runtime_lock.json")
        evaluators[name] = audit.json(root / "evaluation_runtime.json")
        experiments[name] = audit.json(root / "experiment.json")
        summaries[name] = audit.json(root / "baseline_metrics.json")
        for key in ("generated", "automatically_evaluated", "locked_pairs"):
            if summaries[name].get(key) != len(manifest):
                audit.error(f"{name}: {key} is not {len(manifest)}")
        if summaries[name].get("failed") != 0:
            audit.error(f"{name}: generation failures exist")
        if summaries[name].get("dataset_fingerprint_sha256") != lock.get("fingerprint_sha256"):
            audit.error(f"{name}: Stage 7 dataset fingerprint differs")
        if experiments[name].get("pair_count") != len(manifest):
            audit.error(f"{name}: experiment pair_count differs")
    if evaluators["baseline"] != evaluators["adapted"]:
        audit.error("OCR runtime/model/package settings differ. Re-evaluate both saved runs in the same OCR environment.")
    for key in ("seed", "steps", "guidance_scale", "mask_protocol", "preprocessing", "vae_tiling", "font_sha256"):
        values = [runtimes[name].get(key) for name in MODELS]
        if values[0] is None or values[0] != values[1]:
            audit.error(f"Generation runtime setting differs/missing: {key}")
    for key in ("torch_version", "cuda_version", "python_version"):
        if runtimes["baseline"].get(key) != runtimes["adapted"].get(key):
            audit.warn(f"Generation software differs for {key}; see provenance.json.")
    if runtimes["baseline"].get("checkpoint_sha256") == runtimes["adapted"].get("checkpoint_sha256"):
        audit.error("Baseline and adapted generation records contain the same checkpoint hash")
    for key, value in (("seed", 42), ("steps", 50), ("guidance_scale", 30.0),
                       ("mask_protocol", "source_context_letterbox_1024_v3")):
        if runtimes["baseline"].get(key) != value:
            audit.error(f"This analysis expects Stage 8 protocol v3: {key}={value}")

    # The saved engine is a text copy with only the LoRA path replaced by Stage 9.
    engines = {}
    for name in MODELS:
        path = Path(experiments[name].get("model_engine", ""))
        path = path if path.is_absolute() else repo / path
        if path.is_file():
            audit.verify(path, runtimes[name].get("engine_sha256"), f"{name} engine")
            engines[name] = path.read_text(encoding="utf-8")
        else:
            audit.warn(f"Saved {name} engine unavailable; engine equivalence cannot be fully verified.")
    if len(engines) == 2:
        cp = Path(experiments["adapted"].get("checkpoint", ""))
        cp = cp if cp.is_absolute() else repo / cp
        original = engines["adapted"].replace(cp.parent.resolve().as_posix(), "weights/textflux-lora-beta")
        import ast
        if ast.dump(ast.parse(original)) != ast.dump(ast.parse(engines["baseline"])):
            audit.error("Saved inference engine differs beyond the expected LoRA path replacement")
    rows = []
    for pair_id, item in manifest.items():
        if item.get("research_split") != "test" or item.get("official_split") != "eval":
            audit.error(f"{pair_id}: not an official evaluation/test pair")
        if any(pair_id not in score_maps[name] for name in MODELS):
            continue
        target = normalized(item["target_text"])
        if not target:
            audit.error(f"{pair_id}: empty target"); continue
        row = dict(item)
        row.update(target_text=target, target_characters=len(target))
        inputs = {}
        for name, root in roots.items():
            score = score_maps[name][pair_id]
            if normalized(score.get("target_text", "")) != target:
                audit.error(f"{name}/{pair_id}: target differs from Stage 7")
            if score.get("ocr_model") != evaluators[name].get("recognizer"):
                audit.error(f"{name}/{pair_id}: recognizer differs from evaluation runtime")
            prediction = normalized(score.get("ocr_prediction", ""))
            errors = distance(target, prediction)
            exact = int(prediction == target)
            no_detection = int(not prediction)
            try:
                confidence = None if not score.get("ocr_confidence", "").strip() else float(score["ocr_confidence"])
                if confidence is not None and (not math.isfinite(confidence) or not 0 <= confidence <= 1):
                    raise ValueError("confidence outside [0,1]")
                readable = int(bool(prediction) and (exact or (confidence is not None and confidence >= .35)))
                status = "no_arabic_detected" if no_detection else "ok" if readable else "low_confidence"
                saved_cer = float(score["character_error_rate"])
                if not math.isfinite(saved_cer):
                    raise ValueError("non-finite CER")
                if (int(score["character_errors"]) != errors or
                        int(score["target_characters"]) != len(target) or
                        abs(saved_cer - errors / len(target)) > 1e-6 or
                        score["exact_match"] != ("yes" if exact else "no") or
                        score["readable_proxy"] != ("yes" if readable else "no") or
                        score["ocr_status"] != status):
                    audit.error(f"{name}/{pair_id}: cached OCR metrics disagree with recomputed strings")
                if int(score["seed"]) != 42:
                    audit.error(f"{name}/{pair_id}: OCR seed differs")
            except (ValueError, KeyError) as exc:
                audit.error(f"{name}/{pair_id}: invalid OCR values: {exc}"); readable = 0
            folder = root / "outputs" / pair_id / "seed_42"
            source = root / "inputs" / pair_id
            metadata = audit.json(source / "input.json")
            run = audit.json(folder / "run.json")
            inputs[name] = metadata
            if run.get("runtime") != runtimes[name]:
                audit.error(f"{name}/{pair_id}: run runtime disagrees with runtime lock")
            audit.verify(root / "runtime_lock.json", run.get("runtime_lock_sha256"), f"{name}/{pair_id} runtime")
            audit.verify(source / "input.json", run.get("input_metadata_sha256"), f"{name}/{pair_id} metadata")
            crop_hash = audit.verify(folder / "edited_region.png", score.get("crop_sha256"), f"{name}/{pair_id} OCR crop")
            if run.get("output_sha256", {}).get("edited_region.png") != crop_hash:
                audit.error(f"{name}/{pair_id}: generated crop changed after generation")
            reference_hash = audit.verify(source / "target_reference.png", score.get("reference_sha256"), f"{name}/{pair_id} reference")
            if reference_hash != item.get("target_sha256"):
                audit.error(f"{name}/{pair_id}: reference differs from Stage 7")
            for filename in ("source.png", "mask.png", "source_crop.png", "words.txt", "target_reference.png"):
                audit.verify(source / filename, metadata.get("prepared_sha256", {}).get(filename), f"{name}/{pair_id} input")
            row[name + "_prediction"] = prediction
            row[name + "_errors"] = errors
            row[name + "_exact_match"] = exact
            row[name + "_readable_proxy"] = readable
            row[name + "_no_detection"] = no_detection
            row[name + "_cer"] = errors / len(target)
            row[name + "_possible_dot_proxy"] = score.get("dots_proxy") == "no"
            row[name + "_image"] = str(folder / "edited_region.png")
        for key in ("fingerprint", "prepared_sha256", "context_bbox_full_scene", "input_size",
                    "edited_region_bbox", "context_content_bbox"):
            if inputs["baseline"].get(key) != inputs["adapted"].get(key):
                audit.error(f"{pair_id}: baseline/adapted input differs: {key}")
        row["scene_sha256"] = inputs["baseline"].get("full_scene_sha256", "")
        if not re.fullmatch(r"[a-f0-9]{64}", row["scene_sha256"]):
            audit.error(f"{pair_id}: missing full-scene hash for cluster analysis")
        row["exact_transition"] = transition(row, "exact_match")
        row["readable_transition"] = transition(row, "readable_proxy")
        row["cer_change"] = row["adapted_cer"] - row["baseline_cer"]
        rows.append(row)
    verify_training(repo, s9, rows, runtimes, audit)
    for name in MODELS:
        if rows:
            actual = aggregate(rows, name)
            mapping = {"exact_match_count": "exact_matches", "readable_proxy_count": "readable_proxy",
                       "no_detection_count": "no_arabic_detection", "cer": "character_error_rate_including_no_detection"}
            for key, summary_key in mapping.items():
                old = summaries[name].get(summary_key)
                if old is None or not math.isclose(actual[key], old, abs_tol=1e-6):
                    audit.error(f"{name}: summary field {summary_key} disagrees with individual OCR rows")
    reference = None
    if (s9 / "reference_ocr_metrics.json").is_file():
        reference = audit.json(s9 / "reference_ocr_metrics.json")
        audit.warn("Reference OCR uses a different crop preparation from generated OCR in the supplied Stage 9 code. Treat its scores as descriptive calibration, never a ceiling or a normalizer.")
    if len(rows) != len(manifest):
        audit.error("Incomplete paired comparison; no success-only subset will be analyzed")
    return rows, {"reference_ocr": reference, "generation_runtimes": runtimes,
                  "evaluation_runtimes": evaluators, "stage7_lock": lock}


def verify_training(repo, s9, rows, runtimes, audit):
    train = audit.csv(s9 / "prepared/train_clean.csv")
    validation = audit.csv(s9 / "prepared/validation_clean.csv")
    protocol_path = s9 / "prepared/experiment.json"
    protocol = audit.json(protocol_path)
    train_ids = {r["pair_id"] for r in train}
    if train_ids.intersection(r["pair_id"] for r in rows):
        audit.error("Training/test pair ID overlap")
    if train_ids.intersection(r["pair_id"] for r in validation):
        audit.error("Training/validation pair ID overlap")
    test_assets = {r[k] for r in rows for k in ("source_sha256", "target_sha256", "scene_sha256") if r.get(k)}
    for split, items in (("training", train), ("validation", validation)):
        overlaps = [r["pair_id"] for r in items if any(r.get(k) in test_assets
                    for k in ("source_sha256", "target_sha256", "full_scene_sha256"))]
        if overlaps:
            audit.error(f"{split}/core-test shared-image hash overlap: {', '.join(overlaps[:10])}")
    if len(train) != protocol.get("counts", {}).get("stage9_train_after_quarantine"):
        audit.error("Current training manifest count differs from experiment")
    if len(train) < 1000:
        audit.warn(f"Training used only {len(train)} retained pairs. Report that count; results do not establish full-dataset adaptation.")
    receipt_path = s9 / "training/training_complete.json"
    if receipt_path.is_file():
        receipt = audit.json(receipt_path)
        if receipt.get("smoke") is not False or receipt.get("steps") != protocol.get("max_train_steps"):
            audit.error("Training receipt does not describe the planned full training run")
        if receipt.get("experiment_sha256") != audit.track(protocol_path):
            audit.error("Training receipt experiment hash differs")
        if receipt.get("checkpoint_sha256") != runtimes["adapted"].get("checkpoint_sha256"):
            audit.error("Adapted evaluation used a different checkpoint from the training receipt")
    else:
        audit.warn("Training completion receipt missing: final checkpoint provenance cannot be fully verified.")
    checkpoint = s9 / "training/pytorch_lora_weights.safetensors"
    if checkpoint.is_file():
        audit.verify(checkpoint, runtimes["adapted"].get("checkpoint_sha256"), "Adapted checkpoint")
    else:
        audit.warn("Adapted checkpoint file unavailable; comparison uses saved generation hashes.")
    audit.warn("The original Stage 9 receipt does not hash the actual training CSV. Current manifests and hashes support an audit, but cannot prove retrospectively which bytes the trainer read.")
    audit.warn("Overlap checks cover current retained training/validation manifests versus these 200 core test pairs; they do not certify all 981 official test pairs or perceptually similar images.")


def transition(row, metric):
    a, b = row["baseline_" + metric], row["adapted_" + metric]
    return ("both_correct" if a else "gained") if b else ("lost" if a else "both_incorrect")


def aggregate(rows, name):
    n = len(rows)
    chars = sum(r["target_characters"] for r in rows)
    errors = sum(r[name + "_errors"] for r in rows)
    result = {"pairs": n, "target_characters": chars, "character_errors": errors,
              "cer": errors / chars if chars else None}
    for key in METRICS[:3]:
        count = sum(r[name + "_" + key] for r in rows)
        result[key + "_count"] = count
        result[key] = count / n if n else None
    return result


def assign_clusters(rows):
    """Connected components join shared scenes or identical source/target crops.

    Whole clusters, including both models' predictions, are resampled together.
    Exact byte hashes do not identify recompressed or visually similar scenes.
    """
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    owner = {}
    for i, row in enumerate(rows):
        for key in ("scene_sha256", "source_sha256", "target_sha256"):
            asset = row.get(key)
            if not asset:
                continue
            if asset in owner:
                parent[find(i)] = find(owner[asset])
            else:
                owner[asset] = i
    components = defaultdict(list)
    for i, row in enumerate(rows):
        components[find(i)].append(row)
    for members in components.values():
        identifier = "cluster_" + hashlib.sha256("\n".join(sorted(r["pair_id"] for r in members)).encode()).hexdigest()[:16]
        for row in members:
            row["cluster_id"] = identifier
    return len(components)


def sufficient_stats(rows, cluster):
    groups = defaultdict(list)
    for row in rows:
        groups[row["cluster_id"] if cluster else row["pair_id"]].append(row)
    # n, characters, baseline exact/readable/no-detection/errors, adapted same.
    values = []
    for key in sorted(groups):
        group = groups[key]
        line = [len(group), sum(r["target_characters"] for r in group)]
        for name in MODELS:
            line += [sum(r[name + "_" + k] for r in group) for k in METRICS[:3]]
            line += [sum(r[name + "_errors"] for r in group)]
        values.append(line)
    return np.array(values, dtype=np.float64)


def rates(totals):
    denominators = np.stack([totals[..., 0]] * 3 + [totals[..., 1]], axis=-1)
    base = totals[..., 2:6] / denominators
    adapted = totals[..., 6:10] / denominators
    return np.stack([base, adapted, adapted - base], axis=-1)


def bootstrap(rows, repetitions, seed, cluster=True):
    values = sufficient_stats(rows, cluster)
    size = len(values)
    if size < 2:
        return {"units": size, "intervals": None, "reason": "Fewer than two independent resampling units"}
    rng = np.random.default_rng(seed)
    chunks = []
    for start in range(0, repetitions, 256):
        indices = rng.integers(0, size, size=(min(256, repetitions-start), size))
        chunks.append(rates(values[indices].sum(axis=1)))
    draws = np.concatenate(chunks)
    bounds = np.quantile(draws, [.025, .975], axis=0)
    intervals = {}
    for i, metric in enumerate(METRICS):
        intervals[metric] = {name: [float(bounds[0, i, j]), float(bounds[1, i, j])]
                             for j, name in enumerate(("baseline", "adapted", "change"))}
    return {"units": size, "repetitions": repetitions, "seed": seed,
            "method": "paired cluster percentile bootstrap" if cluster else "paired row percentile bootstrap",
            "intervals": intervals}


def exact_mcnemar(gained, lost):
    n = gained + lost
    if n == 0:
        return 1.0
    # Exact two-sided binomial tail under p=0.5; Python integers avoid overflow.
    return min(1.0, (2 * sum(math.comb(n, i) for i in range(min(gained, lost) + 1))) / (2**n))


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    result, running = [0.0] * len(order), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, pvalues[index] * (len(order)-rank)))
        result[index] = running
    return result


def statistical_tests(rows, repetitions, seed):
    mc = []
    for metric in ("exact_match", "readable_proxy"):
        counts = Counter(transition(row, metric) for row in rows)
        mc.append({"metric": metric, **{k: counts[k] for k in ("both_correct", "gained", "lost", "both_incorrect")},
                   "mcnemar_exact_two_sided_p": exact_mcnemar(counts["gained"], counts["lost"])})
    for row, adjusted in zip(mc, holm([r["mcnemar_exact_two_sided_p"] for r in mc])):
        row["holm_p_across_two_metrics"] = adjusted
        row["scope"] = "Secondary row-level diagnostic; independence between rows may fail for shared scenes."
    values = sufficient_stats(rows, True)
    deltas = values[:, 6:10] - values[:, 2:6]
    observed = np.abs(deltas.sum(axis=0))
    k = len(values)
    if k < 2:
        return mc, {"units": k, "tests": None, "reason": "Fewer than two clusters"}
    exact = k <= 16
    total = 2**k if exact else repetitions
    hits = np.zeros(4, dtype=np.int64)
    rng = np.random.default_rng(seed)
    for start in range(0, total, 512):
        count = min(512, total-start)
        if exact:
            bits = (np.arange(start, start+count, dtype=np.uint64)[:, None] >> np.arange(k, dtype=np.uint64)) & 1
            signs = bits.astype(np.float64) * 2 - 1
        else:
            signs = rng.integers(0, 2, (count, k)) * 2 - 1
        hits += (np.abs(signs @ deltas) >= observed - 1e-12).sum(axis=0)
    p = hits / total if exact else (hits + 1) / (total + 1)
    corrected = holm(p.tolist())
    tests = [{"metric": metric, "two_sided_p": float(p[i]), "holm_p_across_four_metrics": corrected[i]}
             for i, metric in enumerate(METRICS)]
    return mc, {"units": k, "draws": total, "enumerated_exactly": exact, "tests": tests,
                "method": "Swap baseline/adapted labels together within each shared-image cluster",
                "assumption": "Independent clusters and exchangeability of model labels under the null; exploratory post-hoc sensitivity test."}


def subgroup_rows(rows):
    output = []
    groups = [("all", "all", rows)]
    for key in FLAGS:
        for value in ("yes", "no"):
            groups.append((key, value, [r for r in rows if r.get(key) == value]))
    for value, low, high in (("1-3", 1, 3), ("4-6", 4, 6), ("7-9", 7, 9), ("10+", 10, 100000)):
        groups.append(("NFC_codepoint_length", value, [r for r in rows if low <= r["target_characters"] <= high]))
    for axis, category, members in groups:
        if not members:
            continue
        a, b = aggregate(members, "baseline"), aggregate(members, "adapted")
        result = {"axis": axis, "category": category, "pairs": len(members),
                  "clusters": len({r["cluster_id"] for r in members}), "descriptive_only": True}
        for metric in METRICS:
            result.update({f"baseline_{metric}": a[metric], f"adapted_{metric}": b[metric],
                           f"change_{metric}": b[metric] - a[metric]})
        output.append(result)
    return output


def confusion_rows(rows):
    output = []
    for name in MODELS:
        counts = Counter()
        for row in rows:
            scope = "empty_OCR_all_deletions" if row[name + "_no_detection"] else "detected_OCR"
            for op, target, prediction in alignment(row["target_text"], row[name + "_prediction"]):
                counts[(scope, op, target, prediction)] += 1
        for (scope, op, target, prediction), count in counts.most_common():
            output.append({"model": name, "scope": scope, "operation": op,
                           "target_character": target, "ocr_character": prediction,
                           "target_codepoint": f"U+{ord(target):04X}" if target else "",
                           "ocr_codepoint": f"U+{ord(prediction):04X}" if prediction else "",
                           "count": count})
    return output


def optional_sample(rows, size, seed):
    buckets = defaultdict(list)
    def category(row):
        if row["exact_transition"] in ("gained", "lost", "both_correct"):
            return row["exact_transition"]
        if row["adapted_no_detection"]:
            return "adapted_no_detection"
        if row["adapted_possible_dot_proxy"]:
            return "possible_dot_proxy_not_visual_label"
        return "both_nonexact_detected"
    for row in rows:
        key = category(row)
        buckets[key].append(row)
    for key, group in buckets.items():
        group.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['pair_id']}".encode()).hexdigest())
    selected, positions = [], Counter()
    while len(selected) < min(size, len(rows)):
        for key in sorted(buckets):
            if positions[key] < len(buckets[key]) and len(selected) < min(size, len(rows)):
                selected.append((key, buckets[key][positions[key]]))
                positions[key] += 1
    return selected


def make_gallery(rows, args, audit):
    out = args.output
    sample = optional_sample(rows, args.sample_size, args.seed)
    assets = out / "optional_spot_check/images"
    assets.mkdir(parents=True, exist_ok=True)
    fontpath = args.repo / "resource/font/Arial-Unicode-Regular.ttf"
    font = ImageFont.truetype(str(fontpath), 18) if fontpath.is_file() else ImageFont.load_default()
    cards, samples, tiles = [], [], []
    for stratum, row in sample:
        pid = row["pair_id"]
        images = [args.baseline / "inputs" / pid / "source_crop.png",
                  args.baseline / "inputs" / pid / "target_reference.png",
                  Path(row["baseline_image"]), Path(row["adapted_image"])]
        labels = ["Source crop", "Target reference", "Stage 8 baseline", "Stage 9 adapted"]
        tile = Image.new("RGB", (1120, 230), "white")
        draw = ImageDraw.Draw(tile)
        draw.text((12, 6), f"{pid} | {stratum}", font=font, fill="black")
        # HTML always shows Unicode Arabic; Pillow contact sheet uses RAQM when available.
        if fontpath.is_file() and features.check("raqm"):
            draw.text((12, 34), row["target_text"], font=font, fill="black", direction="rtl")
        panels = []
        for j, (path, label) in enumerate(zip(images, labels)):
            dest = assets / f"{pid}_{j}.png"
            with Image.open(path) as source:
                img = source.convert("RGB")
                # Full crop content, only aspect-preserving resampling for portable display.
                img.thumbnail((1000, 500), Image.Resampling.LANCZOS)
                img.save(dest)
                small = ImageOps.contain(img, (258, 122), Image.Resampling.LANCZOS)
            x = 8 + 280*j
            draw.text((x, 67), label, font=font, fill="#344054")
            tile.paste(small, (x+(258-small.width)//2, 98+(122-small.height)//2))
            panels.append(f'<figure><figcaption>{label}</figcaption><img src="images/{dest.name}" alt="{html.escape(label)}" loading="lazy"></figure>')
        tiles.append(tile)
        cards.append(f'<section><h2>{html.escape(pid)}</h2><p>Target: <span lang="ar" dir="rtl">{html.escape(row["target_text"])}</span></p><div class="grid">{"".join(panels)}</div><p>Selection group: {html.escape(stratum)}.</p></section>')
        samples.append({"pair_id": pid, "stratum": stratum, "target_text": row["target_text"],
                        "baseline_ocr": row["baseline_prediction"], "adapted_ocr": row["adapted_prediction"],
                        "instructions": "Optional visual inspection only; no answers required."})
    write_csv(out / "optional_spot_check/sample_index.csv", samples)
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Stage 10 optional visual check</title>
<style>body{font:16px system-ui;margin:2rem auto;max-width:1280px;padding:0 1rem;color:#17212b}section{border:1px solid #ccd2da;padding:1rem;margin:1rem 0;border-radius:8px}h2{font-size:1.1rem}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px}figure{margin:0}img{max-width:100%;max-height:220px;object-fit:contain}figcaption{font-weight:600;margin-bottom:10px}span[lang]{font-size:1.5rem}</style>
<h1>Stage 10 optional visual check</h1><p>No form completion is required. Look for spelling, dots, joins, crop alignment and style. These are purposively stratified examples, not an estimate of population human accuracy. A sample of 32 cannot establish overall dot/join correctness.</p>'''
    write_text(out / "optional_spot_check/index.html", page + "".join(cards) + "</html>\n")
    for page_num, start in enumerate(range(0, len(tiles), 4), 1):
        chunk = tiles[start:start+4]
        board = Image.new("RGB", (1120, 230*len(chunk)), "#eeeeee")
        for j, tile in enumerate(chunk):
            board.paste(tile, (0, j*230))
        board.save(out / "optional_spot_check" / f"contact_sheet_{page_num:02d}.png")


def make_figures(rows, result, args, audit):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        audit.warn("matplotlib is missing; tables, statistics and contact sheets were created, but plots were skipped. Install matplotlib and rerun.")
        return
    out = args.output / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.5), layout="constrained")
    colors = ["#526D82", "#087F8C"]
    titles = ["OCR exact match (%)", "OCR-readable proxy (%)", "No OCR detection (%)", "Character error rate"]
    for i, (metric, ax) in enumerate(zip(METRICS, axes)):
        scale = 100 if metric != "cer" else 1
        values = [result["metrics"][name][metric]*scale for name in MODELS]
        ax.bar([0, 1], values, color=colors, width=.6)
        ax.set_xticks([0, 1], ["Stage 8", "Stage 9"])
        ax.set_title(titles[i])
        ax.set_ylim(0, max(1, max(values)*1.25))
        for j, v in enumerate(values):
            ax.text(j, v, f"{v:.1f}" if scale == 100 else f"{v:.3f}", ha="center", va="bottom")
    fig.suptitle(f"Saved paired test results (n={len(rows)}); OCR proxies")
    for extension in ("png", "pdf"):
        fig.savefig(out / f"baseline_vs_adapted.{extension}", dpi=220)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    counts = Counter(r["exact_transition"] for r in rows)
    matrix = np.array([[counts["both_incorrect"], counts["gained"]], [counts["lost"], counts["both_correct"]]])
    ax.imshow(matrix, cmap="Blues")
    for (i, j), v in np.ndenumerate(matrix):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=20,
                color="white" if v > matrix.max()*.55 else "black")
    ax.set_xticks([0, 1], ["Not exact", "Exact"])
    ax.set_yticks([0, 1], ["Not exact", "Exact"])
    ax.set_xlabel("Stage 9 adapted"); ax.set_ylabel("Stage 8 baseline")
    ax.set_title("Paired OCR exact-match transitions")
    for extension in ("png", "pdf"):
        fig.savefig(out / f"exact_transitions.{extension}", dpi=220)
    plt.close(fig)


def make_report(result, args, audit):
    out = args.output
    base, adapted = result["metrics"]["baseline"], result["metrics"]["adapted"]
    boot = result["cluster_bootstrap"]
    table = []
    for key in METRICS:
        interval = (boot["intervals"] or {}).get(key, {}).get("change", [None, None])
        table.append({"metric": key, "baseline": base[key], "adapted": adapted[key],
                      "change_adapted_minus_baseline": adapted[key]-base[key],
                      "cluster_95_ci_change_low": interval[0], "cluster_95_ci_change_high": interval[1],
                      "better_direction": "lower" if key in ("cer", "no_detection") else "higher"})
    write_csv(out / "tables/overall_comparison.csv", table)
    transitions = result["mcnemar_secondary"]
    write_csv(out / "tables/paired_transitions.csv", transitions)
    permutation_tests = result["cluster_label_swap_test"].get("tests")
    write_csv(out / "tables/cluster_label_swap_tests.csv", permutation_tests or [],
              ["metric", "two_sided_p", "holm_p_across_four_metrics"])
    lines = ["Stage 10 TextFlux Arabic paired analysis", f"Paired test images: {base['pairs']}",
             f"Shared-image clusters: {boot['units']}", "CPU analysis only; no manual CSV is required.", "",
             "All changes below are adapted minus baseline."]
    for r in table:
        ci = "unavailable" if r["cluster_95_ci_change_low"] is None else f"[{r['cluster_95_ci_change_low']:.6f}, {r['cluster_95_ci_change_high']:.6f}]"
        lines.append(f"{r['metric']}: {r['baseline']:.6f} -> {r['adapted']:.6f}; change={r['change_adapted_minus_baseline']:+.6f}; exploratory cluster 95% CI={ci}")
    if base["cer"]:
        reduction = (base["cer"]-adapted["cer"])/base["cer"] * 100
        lines.append(f"Relative CER reduction: {reduction:.2f}%")
    lines += ["", "Exact-match transitions:"]
    t = transitions[0]
    lines += [f"  wrong -> exact: {t['gained']}", f"  exact -> wrong: {t['lost']}",
              f"  both exact: {t['both_correct']}", f"  both non-exact: {t['both_incorrect']}", ""]
    if permutation_tests:
        lines.append("Exploratory cluster label-swap tests (Holm-adjusted across four metrics):")
        lines.extend(f"  {test['metric']}: adjusted p={test['holm_p_across_four_metrics']:.6g}"
                     for test in permutation_tests)
        lines.append("")
    delta_exact, delta_cer = adapted["exact_match"]-base["exact_match"], adapted["cer"]-base["cer"]
    lines.append("Observed exact match increased and CER decreased." if delta_exact > 0 and delta_cer < 0
                 else "Inspect the mixed metric changes; the script does not assume improvement.")
    lines += ["Statistical analysis is exploratory: aggregate test results were already observed before Stage 10.",
              "Cluster intervals describe resampling these test assets; they do not capture training-seed variation or establish population-wide Arabic performance.",
              "Row-level McNemar tests are secondary because crops may share scenes. Cluster label-swap tests are reported separately with Holm adjustment.",
              "Source-image hashes cannot recognize recompressed or visually similar scenes.",
              "Subgroup tables overlap and are descriptive; do not infer visual dot/join correctness from OCR strings.",
              "Keep further model/hyperparameter choices on training/validation data; reserve fresh holdout data for subsequent confirmatory claims.", ""]
    reference = result["context"].get("reference_ocr")
    if reference:
        lines += [f"Reference OCR calibration (different crop preparation): exact={reference.get('exact_matches')}/{reference.get('pairs')}; CER={reference.get('character_error_rate')}.",
                  "This is not a ceiling and is not used to normalize model accuracy.", ""]
    lines.append(f"COMPLETE: paired analysis saved. Audit warnings: {len(audit.warnings)}.")
    if audit.warnings:
        lines.append("Audit notes:")
        lines.extend("- " + warning for warning in audit.warnings)
    write_text(out / "stage10_summary.txt", "\n".join(lines) + "\n")
    tex = [r"\begin{tabular}{lrrr}", r"\hline", r"Metric & Baseline & Adapted & Change \\", r"\hline"]
    labels = {"exact_match": "OCR exact (\\%)", "readable_proxy": "OCR readable (\\%)",
              "no_detection": "No detection (\\%)", "cer": "CER"}
    for r in table:
        scale = 1 if r["metric"] == "cer" else 100
        tex.append(f"{labels[r['metric']]} & {r['baseline']*scale:.3f} & {r['adapted']*scale:.3f} & {r['change_adapted_minus_baseline']*scale:+.3f} " + r"\\")
    tex += [r"\hline", r"\end{tabular}", "% Percentage changes are percentage points. CER uses total edits / total target codepoints.",
            "% Exploratory one-run comparison; consult provenance and cluster intervals before publication."]
    write_text(out / "tables/comparison_table.tex", "\n".join(tex)+"\n")
    print("\n".join(lines[:16]), flush=True)
    print(f"Saved: {out / 'stage10_summary.txt'}", flush=True)


def audit_document(audit):
    return {"schema": VERSION, "status": "FAIL" if audit.errors else "PASS_WITH_NOTES" if audit.warnings else "PASS",
            "errors": audit.errors, "warnings": audit.warnings, "input_files_sha256": audit.files}


def run(args):
    audit = Audit(args.repo)
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        print("Auditing saved Stage 8/9 results, inputs and checkpoint provenance...", flush=True)
        rows, context = load_data(args, audit)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        audit.error(f"{type(exc).__name__}: {exc}")
        write_json(args.output / "audit_latest.json", audit_document(audit))
        raise RuntimeError(f"Input audit failed: {exc}. See {args.output / 'audit_latest.json'}") from exc
    if audit.errors:
        write_json(args.output / "audit_latest.json", audit_document(audit))
        raise RuntimeError("Input audit failed; previous results were not refreshed:\n" + "\n".join(audit.errors[:15])
                           + f"\nSee {args.output / 'audit_latest.json'}")
    clusters = assign_clusters(rows)
    if clusters < 20:
        audit.warn(f"Only {clusters} shared-image clusters: uncertainty estimates can be unstable; avoid strong significance/generalization claims.")
    if args.action == "check":
        write_json(args.output / "audit_latest.json", audit_document(audit))
        print(f"Input audit passed: {len(rows)} pairs, {clusters} clusters, {len(audit.warnings)} notes.")
        return
    configuration = {"schema": VERSION, "stage10_script_sha256": digest(Path(__file__)),
                     "inputs": dict(audit.files), "resamples": args.resamples, "seed": args.seed,
                     "sample_size": args.sample_size, "numpy_version": np.__version__}
    lockpath = args.output / "analysis_lock.json"
    if lockpath.is_file() and json.loads(lockpath.read_text(encoding="utf-8")) != configuration:
        raise RuntimeError("Analysis inputs/settings changed. Preserve this output and use --output stage10_arabic_analysis_v2.")
    write_json(lockpath, configuration)
    print(f"Analyzing {len(rows)} pairs in {clusters} clusters; {args.resamples} resamples...", flush=True)
    cluster_boot = bootstrap(rows, args.resamples, args.seed, True)
    row_boot = bootstrap(rows, args.resamples, args.seed+1, False)
    mcnemar, permutations = statistical_tests(rows, args.resamples, args.seed+2)
    result = {"schema": VERSION, "analysis_type": "exploratory post-hoc, single training run",
              "metrics": {name: aggregate(rows, name) for name in MODELS},
              "cluster_bootstrap": cluster_boot, "row_bootstrap_sensitivity_only": row_boot,
              "mcnemar_secondary": mcnemar, "cluster_label_swap_test": permutations, "context": context}
    write_csv(args.output / "tables/pairwise_comparison.csv", rows)
    write_csv(args.output / "tables/subgroup_metrics.csv", subgroup_rows(rows))
    write_csv(args.output / "tables/ocr_character_confusions.csv", confusion_rows(rows),
              ["model", "scope", "operation", "target_character", "ocr_character", "target_codepoint", "ocr_codepoint", "count"])
    cluster_counts = Counter(r["cluster_id"] for r in rows)
    write_csv(args.output / "tables/cluster_sizes.csv",
              [{"cluster_id": key, "pairs": count} for key, count in sorted(cluster_counts.items())])
    for name, chosen in (("improvements", [r for r in rows if r["exact_transition"] == "gained"]),
                         ("regressions", [r for r in rows if r["exact_transition"] == "lost"]),
                         ("adapted_failures", [r for r in rows if not r["adapted_exact_match"]])):
        write_csv(args.output / f"tables/{name}.csv", chosen, list(rows[0]))
    make_gallery(rows, args, audit)
    make_figures(rows, result, args, audit)
    result["audit_warnings"] = audit.warnings
    write_json(args.output / "stage10_metrics.json", result)
    write_json(args.output / "audit_latest.json", audit_document(audit))
    write_json(args.output / "provenance.json", {**configuration, "completed_utc": datetime.now(timezone.utc).isoformat(),
               "python": sys.version, "checks": audit_document(audit)})
    make_report(result, args, audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", nargs="?", choices=("run", "check", "report"), default="run")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--baseline", type=Path, default=Path("stage8_arabic_baseline_context"))
    parser.add_argument("--adapted", type=Path, default=Path("stage9_arabic_lora/test_evaluation"))
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUT))
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261029)
    parser.add_argument("--sample-size", type=int, default=32)
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    for key in ("baseline", "adapted", "output"):
        path = getattr(args, key)
        setattr(args, key, (path if path.is_absolute() else args.repo / path).resolve())
    protected = [args.baseline, args.adapted, args.repo / "stage7_arabic_dataset", args.repo / "stage9_arabic_lora"]
    if args.output == args.repo or any(args.output == p or args.output.is_relative_to(p) or p.is_relative_to(args.output) for p in protected):
        parser.error("Use a separate Stage 10 output directory outside Stage 7/8/9.")
    if args.resamples < 1000 or not 1 <= args.sample_size <= 200 or args.seed < 0:
        parser.error("Use --resamples >=1000, --sample-size 1..200, and a nonnegative seed.")
    if args.action == "report":
        report = args.output / "stage10_summary.txt"
        if not report.is_file():
            parser.error("No Stage 10 report exists. Run python stage10_textflux.py first.")
        latest = args.output / "audit_latest.json"
        if latest.is_file() and json.loads(latest.read_text(encoding="utf-8")).get("status") == "FAIL":
            print("WARNING: latest audit FAILED. The following report is from an earlier successful run.")
        print(report.read_text(encoding="utf-8"))
        print("This is the saved report. Run 'check' to audit current inputs again.")
        return
    try:
        import fcntl
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".stage10.lock").open("a") as guard:
            try:
                fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another Stage 10 process is using this output folder.")
            run(args)
    except Exception as exc:
        print(f"Stage 10 FAILED: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()