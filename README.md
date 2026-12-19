# 🕌 Arabic TextFlux

A research codebase for evaluating Arabic scene-text editing with TextFlux. This project compares a released TextFlux LoRA checkpoint with an Arabic-adapted checkpoint using STIPLAR and EvArEST data.

> **Study focus:** Arabic text accuracy, readability, letter dots and joins, and local visual appearance.

## 📚 Contents

- [Repository files](#-repository-files)
- [Experiment workflow](#-experiment-workflow)
- [Setup](#-setup)
- [Data and model requirements](#-data-and-model-requirements)
- [Reproducibility notes](#-reproducibility-notes)
- [Attribution](#-attribution)

## 🗂️ Repository files

| File | Description |
|---|---|
| [`stage7_textflux.py`](./stage7_textflux.py) | Acquires, audits, and prepares the STIPLAR Arabic data and experiment manifests. |
| [`stage8_textflux.py`](./stage8_textflux.py) | Generates the released TextFlux baseline and runs automatic Arabic OCR evaluation. |
| [`stage9_textflux.py`](./stage9_textflux.py) | Continues training the released TextFlux LoRA checkpoint on Arabic data. |
| [`stage9_dataset.py`](./stage9_dataset.py) | Dataset adapter used by the Stage 9 training workflow. |
| [`stage10_textflux.py`](./stage10_textflux.py) | Performs paired analysis of saved baseline and adapted outputs. |
| [`stage11_textflux.py`](./stage11_textflux.py) | Creates blinded human-review materials and summarizes completed reviews. |
| [`stage12_textflux.py`](./stage12_textflux.py) | Runs a supplementary EvArEST evaluation and review workflow. |
| [`stage13_textflux.py`](./stage13_textflux.py) | Evaluates local appearance with LPIPS, Text Appearance Similarity (TAS), SSIM, and PSNR. |
| [`requirements.txt`](./requirements.txt) | Lists the principal Python packages used by the experiment scripts. |

## 🔬 Experiment workflow

Run the stages in this order:

1. **Stage 7 — Data preparation:** audit the Arabic STIPLAR data and prepare the experiment manifests.
2. **Stage 8 — Baseline:** generate outputs with the released TextFlux checkpoint and evaluate Arabic OCR.
3. **Stage 9 — Arabic adaptation:** continue training the released LoRA checkpoint using the Arabic training split.
4. **Stage 10 — Paired analysis:** compare saved baseline and adapted outputs.
5. **Stage 11 — Human review:** prepare blinded comparisons and summarize reviewer responses.
6. **Stage 12 — External evaluation:** assess the checkpoints on a supplementary EvArEST sample. Keep these results separate from the STIPLAR evaluation.
7. **Stage 13 — Appearance evaluation:** compute appearance metrics from saved Stage 8 and Stage 9 outputs.

For each script, consult its opening documentation and supported command-line options before running it. Some data-preparation and GPU workflows were designed for a cluster environment and may rely on a job launcher; adapt those commands to your machine.

## ⚙️ Setup

Create a Conda environment on your own machine. The name below is an example; choose any name you prefer.

```bash
conda create -n textflux-env python=3.10
conda activate textflux-env
python -m pip install -r requirements.txt
```

The package builds for PyTorch and PaddlePaddle depend on your operating system, CUDA version, and drivers. Install compatible builds for your machine if the general installation reports an error.

## 🧩 Data and model requirements

The experiment scripts were developed alongside the upstream TextFlux repository. They expect the TextFlux inference engine (`run_inference_lora.py`) and, for training, its LoRA trainer (`scripts/train_lora.py`) at the locations described in the scripts. Obtain the compatible upstream code and model checkpoints separately, and follow their licenses and attribution requirements.

This repository contains the experiment scripts; it does not include model weights or datasets. Obtain STIPLAR and EvArEST from their official sources and follow the applicable dataset terms. Do not commit private credentials, restricted dataset files, large checkpoints, or personal reviewer information.

The main quantitative comparison uses a locked 200-pair STIPLAR subset. Human review uses 50 primary pairs and 10 separate diagnostic cases. Stage 12 evaluates a separate 20-scene EvArEST sample; do not pool its results with the STIPLAR results.

## ♻️ Reproducibility notes

- Use the same manifests, model checkpoints, script versions, and inference settings for paired comparisons.
- Keep baseline and adapted outputs matched by case ID for Stages 10 and 13.
- Keep private review answer keys separate from blinded materials until reviewing is complete.
- Stage 13 scores compare normalized local word crops. Interpret them as local appearance measures rather than full-scene reconstruction scores.
- Verify checkpoint identity and metric attribution before reporting automatic OCR comparisons.
