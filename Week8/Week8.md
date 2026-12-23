# Week 8 — Final Model, Report and Documentation

## Overview

Week 8 consolidated all four trained model variants (standard, hard negative, frozen backbone, and intermediate fusion) into one final comparison and codebase that runs top to bottom.

---

## Topics Covered

### Final Consolidated Run

All four models trained and evaluated within a single, clean, top-to-bottom notebook: no duplicate cells, no dead code, correct warm-start dependencies between cells. Total training time on the Kaggle GPU was about 3 hours: standard 5 × 17 min, hard negative 3 × 17 min, frozen 3 × 10 min, fusion 3 × 2 min.

### Final Codebase

22 code cells (plus a title/notes cell added later): imports → both model architectures → dataset → both loss functions → device setup → 4 training loops → 2 evaluation functions → loss curves (all 4 models) → t-SNE (all 4 models) → error analysis → temperature study → qualitative retriever → final summary → model save.

---

## Assignment

Ran the complete, corrected notebook end-to-end and produced one final results table across all four model variants.

---

## Key Results

**Final Recall@K comparison, all models** (first 1,000 training rows = 200 images × 5 captions; fusion: first 100 rows; see Known issues):

| Model | I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 |
|---|---|---|---|---|---|---|
| Standard | 0.163 | 0.669 | 0.821 | 0.144 | 0.684 | 0.841 |
| Hard Negative | 0.189 | 0.833 | 0.946 | 0.176 | 0.855 | 0.954 |
| Frozen Backbone | 0.074 | 0.291 | 0.433 | 0.067 | 0.277 | 0.411 |
| Intermediate Fusion | 0.010 | 0.040 | 0.100 | 0.010 | 0.040 | 0.100 |

**Best overall model: Hard Negative**, best across every metric in both retrieval directions under this evaluation. It also trained 3 epochs longer than the standard model, and in the held-out re-run below, equal extra training of the standard model does at least as well.

All numbers pulled directly from `Notebooks/SOS_endterm_weeks5-8.ipynb`, Cell 20.

### Held-out re-run (added later)

The same recipe on the Karpathy split: 29,000 training images, 1,000 unseen test images, any of the 5 captions correct. Recall@K in %, mean of three seeds:

| Model | I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 on training images |
|---|---|---|---|---|---|---|---|
| Standard InfoNCE (5 epochs) <!-- standard --> | 34.9 | 63.5 | 74.8 | 28.1 | 57.7 | 69.3 | 89.2 |
| + 3 epochs of hard-negative InfoNCE <!-- hard_negative --> | 39.0 | 66.7 | 77.0 | 30.4 | 59.9 | 70.7 | 94.0 |
| + 3 epochs of standard InfoNCE (control) <!-- more_standard --> | 38.8 | 68.0 | 78.4 | 30.2 | 60.4 | 71.6 | 94.8 |
| **Standard InfoNCE, improved recipe (8 epochs)** <!-- improved --> | **46.2** | **75.1** | **83.5** | **35.4** | **66.1** | **76.7** | 88.1 |
| Frozen backbone (3 epochs) <!-- frozen --> | 16.8 | 41.4 | 55.9 | 12.9 | 35.2 | 47.9 | 21.4 |

With the same number of epochs, ordinary InfoNCE does at least as well as hard-negative InfoNCE: level on R@1 and slightly ahead on R@5 and R@10. Fine-tuning clearly beats the frozen backbone. An improved recipe (crops and flips, batches of 128, weight decay, separate learning rates, warm-up and cosine decay) with the same model, loss and number of epochs gains 5 to 7 points on every measure. The gap between training and test images shows strong overfitting, which the improved recipe narrows but does not remove. The fusion model was not repeated. Details: [`heldout/`](../heldout/).

---

## Reflection Questions

**Q1: What does the full 4-way comparison establish, taken together?**
Taking the known issues into account:
- **Fine-tuned >> frozen backbone.** The gap is large enough to survive the caveats (training-set evaluation, different epochs and learning rates).
- **Hard-negative > standard** on this metric, but it is confounded with 3 extra epochs and a lower learned temperature. The held-out re-run with an equal-epochs control found no gain from hard negatives.
- **Late vs intermediate fusion: not established.** The fusion variant was at chance because of design and training issues (Week 6, Q2), not necessarily because of the fusion strategy.
- None of the numbers in the original table is a held-out, standard-protocol Flickr30k score; those are in the re-run table.

**Q2: If given more compute/time, what would be the highest-leverage next experiment?**
(The first step below has since been done; see the held-out re-run above.) First, fix the evaluation: split Flickr30k by image (e.g. the standard Karpathy 29k/1k/1k split), retrain on the train split with the corrected temperature initialisation, and report Recall@K on 1,000 unique test images with all five captions counted as correct. Only then are the variants comparable with each other and with published numbers. After that, train the intermediate fusion model the way it is evaluated (a pairwise matching head), on the full data with the same epoch budget, to test whether its poor result was architectural or an artefact of the setup.

---

**Notebook:** `Notebooks/SOS_endterm_weeks5-8.ipynb`, Cell 20 (final results summary) and Cell 21 (final model save), consolidating outputs from all preceding cells (0–19).

## Conclusion & Next Steps

The project delivers a complete CLIP-inspired pipeline: every architectural decision justified from Week 1's theory, every component implemented from scratch, and every ablation (hard negatives, frozen backbone, fusion strategy) run and reported, including the ones that didn't work as hoped.

## Known issues

A later review found the following. The code fixes are in the notebook source, but the committed outputs (and every number above except the held-out re-run) are from the original run:
- **No train/test split:** all Recall@K numbers in the original table are on training rows (re-measured on unseen images in the held-out re-run).
- **Duplicated images in the evaluation rows:** the same-row-only metric caps R@1 at ≈ 0.2 (re-measured with the standard protocol).
- **Temperature initialised at τ ≈ 1.07** instead of 0.07 (fixed in source).
- **Hard-negative loss reused the image-side negatives for the text→image term** (fixed in source, unit-tested).
- **3-pair last batch per epoch** (fixed in source with `drop_last=True`). The "Final Loss" values in the summary cell (0.1599, 0.0374, 0.0147) are losses on that 3-pair batch, not meaningful training losses. Use the epoch averages instead: 2.1796 (standard), 0.8909 (hard negative), 2.0302 (frozen), 3.2533 (fusion).
- **Qualitative retriever showed one image five times** (fixed in source).
- **No seeds** (added in source).

Project complete.
