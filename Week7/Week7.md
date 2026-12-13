# Week 7 — Error Analysis and Improvements

## Overview

Week 7 dug into *why* the hard-negative model still gets things wrong, studied temperature sensitivity, compared a frozen backbone against full fine-tuning, and built a qualitative text-to-image retriever.

---

## Topics Covered

### Error Analysis

For each image, checks whether the top-1 retrieved caption matches the correct one; when it doesn't, logs both captions and their similarity scores.

### Temperature Study

Sweeps fixed temperature values against precomputed embeddings to see how loss responds to sharper/softer similarity distributions.

### Frozen vs. Fine-Tuned Backbone

`model_frozen` freezes both ResNet18 and DistilBERT backbones (only projection heads + temperature train), isolating how much of the model's performance comes from backbone adaptation vs. the shared embedding space alone. It was trained from scratch for 3 epochs at lr = 1e-3 (the fine-tuned models used 1e-4 and 5e-5), so the comparison is not perfectly like-for-like.

---

## Assignment

Ran error analysis on 500 samples, swept 7 temperature values, trained a frozen-backbone model (3 epochs, full dataset), and built a qualitative retriever showing top-5 images for 3 text queries.

---

## Key Results

**Frozen Backbone Recall@K (1000 samples):**

| Direction | R@1 | R@5 | R@10 |
|---|---|---|---|
| Image→Text | 0.074 | 0.291 | 0.433 |
| Text→Image | 0.067 | 0.277 | 0.411 |

**Sample failure case:**
Image `1000092795.jpg`: the reference caption "Two young, White males are outside near many bushes" (similarity 0.920) lost to "Two young guys with shaggy hair look at their hands..." (similarity 0.967). But that "retrieved" caption is another of the *same image's* five captions (it is row 0 of the CSV, while this query is row 1). In fact, **all five printed failures retrieve one of the image's own captions**: rows 1–4 of `1000092795.jpg` all retrieve its row-0 caption, and the `10002456.jpg` case retrieves another of that image's captions. Under the standard Flickr30k protocol, which counts any of an image's five captions as correct, these are hits. The error analysis is mostly measuring the metric issue described in Week 5.

**Learned (log-)temperatures:** standard −1.0149 (τ = 0.3624), hard negative −1.3323 (τ = 0.2639), frozen backbone −2.9089 (τ = 0.0545), intermediate fusion −0.0323 (τ = 0.9682). All started at 0.07 (τ ≈ 1.07; see the Week 2 known issue). The frozen model, trained at a 10× higher learning rate, moved furthest. On the hard-negative model's embeddings, the loss on one batch is lowest around τ = 0.05–0.07 (0.28–0.31), well below the τ = 0.26 it had learned, which suggests the learned temperatures were still too high when training stopped.

All numbers pulled directly from `Notebooks/SOS_endterm_weeks5-8.ipynb`, Cell 14 (frozen Recall@K), Cell 17 (error analysis output), and Cell 18 (temperature study).

**Qualitative retriever:** the image index was built from the first 1,000 caption rows, i.e. 200 images each repeated five times, so each query's "top 5" in the committed output is a single image shown five times (for example, one dog photo at similarity 0.982 for *a dog playing in the park*). The retrieved images are relevant, but the figure shows one result, not five. The notebook source now indexes each image once (not re-run).

---

## Reflection Questions

**Q1: Why does the frozen backbone underperform so much (R@1 0.074 vs. 0.189 for hard negative)?**
With the backbones frozen, only the projection heads can adapt, so the underlying visual and linguistic features stay exactly as pretrained on ImageNet/general text and never specialise to Flickr30k's image-caption distribution. The gap is large even against the standard model (0.074 vs 0.163), which strongly suggests that fine-tuning does substantial work. The different epoch counts and learning rates mean the exact size of the gap should not be over-read.

**Q2: What do many of the "failure" cases in error analysis actually reveal?**
All five printed top-1 "errors" retrieve another caption of the same image. Flickr30k has 5 captions per image, and the notebook's metric accepts only the same-row caption. So these are not model errors at all but artefacts of the evaluation protocol (see Week 5, Known issues).

---

**Notebook:** `Notebooks/SOS_endterm_weeks5-8.ipynb`, Cell 10 (frozen-backbone training), Cell 17 (error analysis), Cell 18 (temperature study), Cell 19 (qualitative retriever), and the Frozen Backbone portions of Cell 14 (evaluation).

## Conclusion & Next Steps

Week 7 indicated that backbone fine-tuning matters a lot at this scale, and that the printed top-1 "misses" are evaluation artefacts rather than true model failures.

In **Week 8**, all four model variants are consolidated into a final, single-notebook comparison.
