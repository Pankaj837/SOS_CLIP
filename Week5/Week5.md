# Week 5 — Training Loop and Evaluation


## Overview

Week 5 moved from a verified forward pass (Week 4) to a full training loop with checkpointing, LR scheduling, and Recall@K evaluation, closing the mid-term/end-term gap by running the first complete training pass on Flickr30k.

---

## Topics Covered

### Training Loop

Adam optimizer (lr=1e-4), StepLR scheduler (step_size=3, gamma=0.5), checkpoint saved every epoch to `clip_epoch_{N}.pt`.

```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
```

### Recall@K Evaluation

Computed on the first 1,000 rows of the dataset, in both image→text and text→image directions. These rows are **not held out**: every model was trained on all 158,915 pairs. And because the CSV is sorted by image, the 1,000 rows are 200 images × 5 captions. See Known issues below.

### t-SNE

2D projection of image and text embeddings to visually inspect whether the two modalities land in a shared, structured space.

---

## Assignment

Trained the standard `CLIPModel` for 5 epochs on the full 158,915-pair dataset (batch 64, ≈ 17 min per epoch on a Kaggle GPU), evaluated Recall@K, and visualized the resulting embedding space with t-SNE.

---

## Key Results

**Training loss per epoch:**

| Epoch | Avg Loss |
|---|---|
| 1 | 3.4269 |
| 2 | 3.0827 |
| 3 | 2.7469 |
| 4 | 2.4139 |
| 5 | 2.1796 |

**Recall@K (Standard Model, 1000 samples):**

| Direction | R@1 | R@5 | R@10 |
|---|---|---|---|
| Image→Text | 0.163 | 0.669 | 0.821 |
| Text→Image | 0.144 | 0.684 | 0.841 |

All numbers pulled directly from `Notebooks/SOS_endterm_weeks5-8.ipynb`, Cell 8 (loss per epoch) and Cell 14 (Recall@K). (An earlier run of the same code in the mid-term notebook gave I2T 0.174 / 0.692 / 0.853 and T2I 0.151 / 0.725 / 0.862, which shows the run-to-run spread.)

---

## Reflection Questions

**Q1: Why does loss decrease smoothly but R@1 stay relatively low (0.163)?**
Mostly because of how R@1 is computed here, not because of the model. Each of the 200 evaluation images appears as five identical rows, and only the caption in the *same row* counts as correct. Those five rows get the same ranking, so at most one of them can have "its" caption at rank 1: **image→text R@1 cannot exceed 0.2**, and text→image R@1 is capped the same way by the five tied copies of each image. Measured against that ceiling, 0.163 is high, and the jump to R@5 = 0.669 shows the model usually ranks the image's own captions at the top. (The original first explanation here, about too few negatives limiting top-1 precision, may also contribute, but this metric cannot show it.)

**Q2: Why checkpoint every epoch rather than just at the end?**
Enables warm-starting later experiments (hard negative fine-tuning in Week 6) from the best intermediate state, and protects against losing progress on long Kaggle sessions.

---

**Notebook:** `Notebooks/SOS_endterm_weeks5-8.ipynb`, Cells 7–8 (device setup, standard training), Cell 12 (`evaluate_recall`), and the Standard Model portions of Cells 14–16 (evaluation run, loss curves, t-SNE).
## Known issues

- **Evaluation on training data.** There is no train/test split: Recall@K, t-SNE, error analysis and the retriever all use the first rows of the same dataset the models were trained on. The numbers measure fit to training pairs, not generalisation.
- **Duplicate images in the evaluation set.** The 1,000 rows are 200 images × 5 captions, and only the same-row caption counts as a hit. This caps R@1 at about 0.2 and makes R@1 and R@5 incomparable with published Flickr30k numbers (which use 1,000 *unique* test images and count any of the five captions).
- **Temperature initialisation** (see Week 2): training started at τ ≈ 1.07 and reached only τ = e^−1.0149 ≈ 0.36 after 5 epochs, which limits how low the loss can go.
- The last training batch of every epoch had only 3 pairs (158,915 = 2,483 × 64 + 3). Those are the downward spikes in the loss curves.
- No seeds were set.

The notebook source now fixes the temperature initialisation, drops the partial batch and sets seeds. A proper evaluation still needs a GPU re-run: split by image (for example the standard 29k/1k/1k Karpathy split), train on the train split only, and evaluate on 1,000 unique test images with all five captions counted as correct.

## Conclusion & Next Steps

Week 5 produced a fully trained baseline model and an end-to-end evaluation pipeline (see Known issues for what the numbers do and do not measure).

In **Week 6**, hard negative mining and an intermediate fusion variant are compared against this baseline.
