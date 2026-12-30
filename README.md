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

### On images the models never saw

The original evaluation used training rows, so I repeated the experiment with the standard Karpathy split of Flickr30k:
29,000 training images and 1,000 unseen test images, counting any of an image's five captions as correct. Recall@K in %,
mean of three seeds:

| Model | I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 on training images |
|---|---|---|---|---|---|---|---|
| Standard InfoNCE (5 epochs) <!-- standard --> | 34.9 | 63.5 | 74.8 | 28.1 | 57.7 | 69.3 | 89.2 |
| + 3 epochs of hard-negative InfoNCE <!-- hard_negative --> | 39.0 | 66.7 | 77.0 | 30.4 | 59.9 | 70.7 | 94.0 |
| + 3 epochs of standard InfoNCE (control) <!-- more_standard --> | 38.8 | 68.0 | 78.4 | 30.2 | 60.4 | 71.6 | 94.8 |
| **Standard InfoNCE, improved recipe (8 epochs)** <!-- improved --> | **46.2** | **75.1** | **83.5** | **35.4** | **66.1** | **76.7** | 88.1 |
| Frozen backbone (3 epochs) <!-- frozen --> | 16.8 | 41.4 | 55.9 | 12.9 | 35.2 | 47.9 | 21.4 |

- **A better training recipe helps most.** With the same model, loss and total of 8 epochs as the control, it gains 5 to 7
  points on every measure. It adds random crops and flips, batches of 128, weight decay, lower learning rates for the
  backbones than for the projection heads, and warm-up with cosine decay, and keeps the best epoch on the validation
  images. The changes were made together, so the runs do not show how much each one contributes.
- **Hard negatives gave no measurable gain.** Three more epochs of the ordinary loss do at least as well as three epochs of
  the hard-negative loss: level on R@1 (within 0.3 points) and 0.5 to 1.4 points ahead on R@5 and R@10. One reason:
  with the temperature fixed (τ ≈ 0.03) the ordinary loss already concentrates on the hardest negatives, so the two losses
  are almost equal (both average 0.091 in the first extra epoch). The original run had τ ≈ 0.3, where they differ a lot,
  so this does not settle why hard negatives scored higher there; the extra training is one possible cause.
- **Fine-tuning beats a frozen backbone clearly**, about 2× on R@1.
- **The models overfit.** The last column scores 1,000 training images in the same way: the notebook's recipe reaches
  89–95% there against 35–39% on new images. The improved recipe narrows the gap but does not close it: 88% against 46%.

Seeds differ by up to 1.7 points (standard deviation). The runs use the notebook's own model and loss code, with the
fixes listed under [Known issues](#known-issues); the improved recipe changes only the training. The fusion model was not repeated. Scripts and per-seed results:
[`heldout/`](heldout/).

### Original run (training rows)

Recall@K from the end-term notebook (`Notebooks/SOS_endterm_weeks5-8.ipynb`, Cell 20). The full analysis is in
[`Week8/Week8.md`](Week8/Week8.md).

| Model | I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 |
|---|---|---|---|---|---|---|
| Standard (late fusion, 5 epochs) | 0.163 | 0.669 | 0.821 | 0.144 | 0.684 | 0.841 |
| **Hard-negative InfoNCE** (+3 epochs from standard) | **0.189** | **0.833** | **0.946** | **0.176** | **0.855** | **0.954** |
| Frozen backbone (3 epochs) | 0.074 | 0.291 | 0.433 | 0.067 | 0.277 | 0.411 |
| Intermediate (cross-attention) fusion (3 epochs, 20k subset)¹ | 0.010 | 0.040 | 0.100 | 0.010 | 0.040 | 0.100 |

**How to read these numbers.** They come from the first 1,000 rows of the *training* data, i.e. 200 images × 5
captions. This run had no held-out split, and only the same-row caption counts as correct. This protocol caps R@1 at about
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
├── heldout/                             runs scored on unseen test images: scripts, results per seed
├── tests/test_losses.py                 unit tests for the two loss functions (read from the notebooks)
├── tests/test_heldout.py                Recall@K checks; the README table must match the saved results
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
[`hsankesara/flickr-image-dataset`](https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset)
(`results.csv` with pipe-separated `image_name | comment_number | comment`, plus the image folder). The notebooks read it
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

**Held-out evaluation.** Download `flickr30k-images.zip` and `flickr_annotations_30k.csv` from
[`nlphuji/flickr30k`](https://huggingface.co/datasets/nlphuji/flickr30k) into a folder, then:

```bash
python heldout/rerun_heldout.py prepare --data DIR
python heldout/rerun_heldout.py train --data DIR --seed 0      # about 2.7 hours on a laptop RTX 3050 (6 GB)
python heldout/train_improved.py --data DIR --seed 0           # improved recipe, about 1.1 hours
```

**Reproducibility.** The notebooks' committed outputs are from the original Kaggle runs and were not re-executed. The
bug fixes listed below, and seeds, were added to the notebook source afterwards, so running a notebook again gives
different numbers. The held-out results come from the fixed code.

### Checks (CI)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU wheel is enough for the tests
pip install -r requirements-dev.txt
ruff check .     # lints the notebooks and tests (config in pyproject.toml)
pytest           # loss and Recall@K tests, CPU only, no dataset needed
```

The tests load `infonce_loss` and `hard_negative_infonce_loss` straight from both notebooks. They check log N at
uniform similarity, symmetry between the modalities, equivalence of the two losses when all negatives are kept, and
exact hardest-k selection against a hand-written reference. They also check Recall@K against a hand count, and that
the held-out table above matches the saved results. CI also validates both notebooks against the nbformat
schema.

## Known issues

These were found in a later review and are documented in detail in the week write-ups.

| Issue | Effect on reported results | Status |
|---|---|---|
| No train/test split: Recall@K, t-SNE, error analysis and the retriever use rows the models were trained on | Numbers measure fit to training pairs, not generalisation | Recall@K re-measured on the Karpathy split (see [Results](#results)); t-SNE, error analysis and retriever figures are still from training rows |
| Evaluation rows are 200 images × 5 captions, and only the same-row caption counts | R@1 capped at ≈ 0.2; all five printed "failure cases" are actually other captions of the same image | Re-measured with the standard protocol (unique images, any of 5 captions correct) |
| Temperature parameter is a log-τ but was initialised to 0.07, i.e. τ ≈ 1.07 | Slower training; learned τ only reached 0.36 (standard), 0.26 (hard negative), 0.97 (fusion) | Fixed in source |
| Hard-negative loss reused the image-side hardest negatives for the text→image term | Text→image direction did not mine its own hard negatives | Fixed in source, unit-tested |
| Last batch of each epoch had 3 pairs (158,915 = 2,483 × 64 + 3) | Downward spikes in the loss curves; "Final Loss" in the summary is a 3-pair number | Fixed in source (`drop_last=True`) |
| Fusion model trained on own-caption pairs but evaluated on all pairs | Chance-level retrieval; does not measure late vs intermediate fusion | Documented (Week 6) |
| Retriever index contained each image 5 times | Each "top 5" figure shows one image five times | Fixed in source |
| Hard-negative model trained 3 epochs longer than the standard model; no seeds | Part of its gain may be extra training | Tested with an equal-epochs control and three seeds: no gain on unseen images at the corrected temperature. Not tested at the original run's higher temperature |

## Status

This repository contains the completed work for Weeks 1–8 of the CS38 project, submitted as the end-term report.

## License

[MIT](LICENSE)
