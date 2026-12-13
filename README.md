# SOS_CLIP: CLIP-style image–text retrieval from scratch

![CI](https://github.com/Pankaj837/SOS_CLIP/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/HF-Transformers-FFD21E?logo=huggingface&logoColor=black)
![Dataset](https://img.shields.io/badge/Dataset-Flickr30k-blue)
![License](https://img.shields.io/badge/License-MIT-green)

**CS38: Multimodal Machine Learning** (Summer of Science)

This repo builds a CLIP-inspired dual encoder from scratch in PyTorch and trains it contrastively on Flickr30k for
image↔text retrieval. It contains eight weekly write-ups, two Kaggle notebooks that implement and run everything, and
four model variants compared against each other: standard InfoNCE, hard-negative InfoNCE, a frozen backbone, and
intermediate (cross-attention) fusion.

## Project goal

The goal is a solid, scalable understanding of multimodal machine learning, built by implementing a complete, modular
image-text contrastive learning pipeline. The work goes from foundational theory to a fully evaluated dual-encoder
retrieval system with hard-negative mining, a fusion-strategy comparison and a backbone-freezing ablation.

## What was built

- **Model:** ResNet18 (ImageNet-pretrained) and DistilBERT (CLS token) encoders, each with a linear projection into a
  shared 256-d space, L2-normalised, and a learnable temperature.
- **Loss:** symmetric InfoNCE over in-batch negatives (batch 64), plus a hard-negative variant that keeps only the 10
  most similar negatives per query.
- **Training:** full fine-tuning on all 158,915 Flickr30k caption pairs (31,783 images × 5 captions), Adam with StepLR,
  checkpoints every epoch, about 3 GPU-hours in total on Kaggle.
- **Analysis:** Recall@K in both directions, t-SNE, error analysis, a temperature study and a text→image retriever.

## Results

Recall@K from the end-term notebook (`Notebooks/SOS_endterm_weeks5-8.ipynb`, Cell 20). The full analysis is in
[`Week8/Week8.md`](Week8/Week8.md).

| Model | I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 |
|---|---|---|---|---|---|---|
| Standard (late fusion, 5 epochs) | 0.163 | 0.669 | 0.821 | 0.144 | 0.684 | 0.841 |
| **Hard-negative InfoNCE** (+3 epochs from standard) | **0.189** | **0.833** | **0.946** | **0.176** | **0.855** | **0.954** |
| Frozen backbone (3 epochs) | 0.074 | 0.291 | 0.433 | 0.067 | 0.277 | 0.411 |
| Intermediate (cross-attention) fusion (3 epochs, 20k subset)¹ | 0.010 | 0.040 | 0.100 | 0.010 | 0.040 | 0.100 |

**How to read these numbers.** They come from the first 1,000 rows of the *training* data, i.e. 200 images × 5
captions. There is no held-out split, and only the same-row caption counts as correct. This protocol caps R@1 at about
0.2 and is not comparable with published Flickr30k results (see [Known issues](#known-issues)). Within this protocol, the
hard-negative model scores best on every metric (it also trained 3 epochs longer), and fine-tuning beats a frozen
backbone by a wide margin. ¹The fusion model was scored on the first 100 rows, where these values are chance level.

## Repo layout

```
SOS_CLIP
├── README.md
├── Week1/Week1.md … Week8/Week8.md      weekly write-ups (theory, what was built, results, known issues)
├── Notebooks/
│   ├── SOS_midterm_weeks1-4.ipynb       dataset, encoders, CLIPModel, InfoNCE (+ a first training run)
│   └── SOS_endterm_weeks5-8.ipynb       training of all 4 variants, evaluation, ablations, analysis
├── tests/test_losses.py                 unit tests for the two loss functions (read from the notebooks)
├── requirements.txt                     notebook dependencies
├── requirements-dev.txt                 CI / test dependencies
├── pyproject.toml                       ruff and pytest configuration
└── .github/workflows/ci.yml             notebook validation, ruff, pytest
```

Each `WeekX.md` contains an overview, the topics covered and why they matter, the work done, key results, known
issues, and pointers to the notebook cells. **Cell N** means the N-th code cell of the notebook, counting from 0
(each notebook also has a title/notes cell at the top, which is not counted).

## Weekly progression

**Week 1: foundations of multimodal ML.** Core challenges (representation, alignment, fusion, translation,
co-learning), the four fusion strategies, and why late fusion (CLIP-style) was chosen.

**Week 2: contrastive learning.** InfoNCE, symmetric cross-entropy, learnable temperature, why hard negatives become
necessary, and the random-model sanity check (loss ≈ log 64).

**Week 3: architecture and related work.** Dual encoder with projection heads, Recall@K, and a survey of CLIP, ALIGN,
BLIP and Flamingo.

**Week 4: pipeline implementation.** Flickr30k loader (158,915 pairs) and a full `CLIPModel` forward pass. The
untrained loss is 4.1591, against log 64 = 4.1589.

**Week 5: training and evaluation.** A 5-epoch training run with checkpointing and LR scheduling, plus Recall@K and
t-SNE.

**Week 6: hard negatives and fusion.** Hard-negative InfoNCE warm-started from the standard model, and an intermediate
(cross-attention) fusion variant.

**Week 7: error analysis.** Failure cases, a temperature study, frozen vs fine-tuned backbones, and a qualitative
text→image retriever.

**Week 8: final comparison.** All four variants consolidated in one top-to-bottom notebook.

## Run it

**Data.** Flickr30k from the Kaggle dataset
[`hsankesara/flickr-image-dataset`](https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset) (
`results.csv` with pipe-separated `image_name | comment_number | comment`, plus the image folder). The notebooks read it
from `/kaggle/input/datasets/hsankesara/flickr-image-dataset/flickr30k_images/`. Elsewhere, download it (for example
with `kaggle datasets download hsankesara/flickr-image-dataset`) and edit `csv_path` / `images_path` in the dataset
cell.

**Kaggle (how the results were produced).** Create a notebook, attach the dataset above, enable a GPU accelerator and
internet access (pretrained ResNet18 / DistilBERT weights are downloaded on first use), import a notebook from
`Notebooks/`, and run all cells. Each notebook is self-contained. The original end-term run took about 3 hours of
training on a Kaggle GPU (17 min per full-data epoch with fine-tuning, 10 min with frozen backbones). Checkpoints go to
`/kaggle/working/checkpoints/`.

**Locally (needs a CUDA GPU for reasonable speed).**

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Notebooks/SOS_endterm_weeks5-8.ipynb
```

**Reproducibility.** The committed outputs are from the original Kaggle runs and were not re-executed. The bug fixes
listed below, and seeds, were added to the notebook source afterwards, so a re-run will give different (expected:
better-founded) numbers.

### Checks (CI)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU wheel is enough for the tests
pip install -r requirements-dev.txt
ruff check .     # lints the notebooks and tests (config in pyproject.toml)
pytest           # loss-function unit tests, CPU only, no dataset needed
```

The tests load `infonce_loss` and `hard_negative_infonce_loss` straight from both notebooks. They check log N at
uniform similarity, symmetry between the modalities, equivalence of the two losses when all negatives are kept, and
exact hardest-k selection against a hand-written reference. CI also validates both notebooks against the nbformat
schema.

## Known issues

These were found in a later review and are documented in detail in the week write-ups.

| Issue | Effect on reported results | Status |
|---|---|---|
| No train/test split: Recall@K, t-SNE, error analysis and the retriever use rows the models were trained on | Numbers measure fit to training pairs, not generalisation | Needs a GPU re-run with an image-level split (e.g. Karpathy 29k/1k/1k) |
| Evaluation rows are 200 images × 5 captions, and only the same-row caption counts | R@1 capped at ≈ 0.2; all five printed "failure cases" are actually other captions of the same image | Needs a re-run with the standard protocol (unique images, any of 5 captions correct) |
| Temperature parameter is a log-τ but was initialised to 0.07, i.e. τ ≈ 1.07 | Slower training; learned τ only reached 0.36 (standard), 0.26 (hard negative), 0.97 (fusion) | Fixed in source |
| Hard-negative loss reused the image-side hardest negatives for the text→image term | Text→image direction did not mine its own hard negatives | Fixed in source, unit-tested |
| Last batch of each epoch had 3 pairs (158,915 = 2,483 × 64 + 3) | Downward spikes in the loss curves; "Final Loss" in the summary is a 3-pair number | Fixed in source (`drop_last=True`) |
| Fusion model trained on own-caption pairs but evaluated on all pairs | Chance-level retrieval; does not measure late vs intermediate fusion | Documented (Week 6) |
| Retriever index contained each image 5 times | Each "top 5" figure shows one image five times | Fixed in source |
| Hard-negative model trained 3 epochs longer than the standard model; no seeds | Part of its gain may be extra training | Documented; seeds added |

## Status

This repository contains the completed work for Weeks 1–8 of the CS38 project, submitted as the end-term report.

## License

[MIT](LICENSE)
