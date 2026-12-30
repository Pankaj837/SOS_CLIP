# Week 3 — Architecture Deep Dive and Related Work

## Overview

Week 3 covered the dual-encoder architecture, projection heads, and Recall@K - the standard retrieval metric, plus a survey of the wider multimodal landscape.

---

## Topics Covered

### Dual Encoder

Two independent networks, one per modality, sharing no weights:

- **ImageEncoder:** ResNet18 (pretrained, classification head removed) → 512-d features → Linear(512, 256)
- **TextEncoder:** DistilBERT → CLS token (768-d) → Linear(768, 256)

Both outputs L2-normalized so dot product = cosine similarity.

### Recall@K

Given a query, what fraction of the time does the correct match appear in the top K results? Computed in both directions (image→text, text→image) at K = 1, 5, 10

**Definition:** For Q queries, let rankᵢ be the position of the correct match for query i (rank 1 = top result). Then:

Recall@K = (1/Q) · Σᵢ 𝟙[rankᵢ ≤ K]

where 𝟙[·] equals 1 when the correct match falls within the top K and 0 otherwise, and the sum runs over all Q queries (i = 1, …, Q). If each query has exactly one correct match, this is simply the fraction of queries whose correct match appears in the top K. Flickr30k has **five captions per image**, so the standard protocol ranks each *unique* image against all captions and counts an image→text hit if *any* of its five captions is in the top K. The notebooks instead treat each (image, caption) row as its own query with exactly one correct partner; see *Known issues* in Week 5 for what that does to the numbers.

### Related Work

CLIP (Radford et al., 2021) — the central reference. Also surveyed: ALIGN (1.8B noisy pairs), BLIP (contrastive + generative), Flamingo (in-context multimodal LM).

---

## Assignment

Studied why dual encoders (vs. cross-encoders) enable efficient large-scale retrieval, and why Recall@K is the correct metric for a ranking problem rather than a classification one.

---

## Key Results

Conceptual week: architecture decisions validated in Week 4's implementation (`Notebooks/SOS_midterm_weeks1-4.ipynb`) and evaluated with real Recall@K numbers starting Week 5 (`Notebooks/SOS_endterm_weeks5-8.ipynb`, Cell 12 `evaluate_recall`). Architectural concepts implemented in Week 4 (`Notebooks/SOS_midterm_weeks1-4.ipynb`, Cells 1–2 `ImageEncoder`/`TextEncoder`, Cell 5 `CLIPModel`).

---

## Reflection Questions

**Q1: Why a dual encoder instead of a cross-encoder?**
A cross-encoder must be run fresh for every query-document pair, making large-scale retrieval too slow. A dual encoder lets you precompute all image embeddings once and only run the (cheap) text encoder per query.

**Q2: Why L2-normalize before computing similarity?**
So dot product equals cosine similarity, and all embeddings lie on a unit hypersphere. InfoNCE itself does not require this, but it keeps the logits bounded, so that the temperature controls their scale.

---

## Conclusion & Next Steps

Every line of Week 4's code has a reason that traces back to this week's architectural reasoning.

In **Week 4**, the pipeline gets implemented and verified end-to-end.
