# Week 6 — Hard Negative Mining and Fusion Comparison


## Overview

Week 6 covered two extensions to the Week 5 baseline: hard-negative mining (warm-started from the fully-trained standard model) and a from-scratch intermediate fusion variant, compared against the late-fusion baseline.

---

## Topics Covered

### Hard Negative Mining

Instead of treating all 63 in-batch negatives equally, the top-K most confusing negatives (highest similarity, excluding the true match) are selected for the cross-entropy loss:

```python
def hard_negative_infonce_loss(image_embeddings, text_embeddings, temperature, top_k=10):
    sim_matrix = image_embeddings @ text_embeddings.T
    ...
    _, hard_neg_idx = sim_negatives.topk(k, dim=1)
```

Warm-started from `clip_epoch_5.pt`, the fully trained standard model, so it starts from an already good baseline. Note that this also gives the hard-negative model **3 extra epochs** (8 in total against 5). The standard model's loss was still falling by ≈ 0.23 per epoch, so part of the improvement may come from the extra training alone. Continuing standard training for 3 more epochs is the matching control; it was run later on unseen images over three seeds, and plain InfoNCE did at least as well (see the README and Week 8).

Hard-negative losses are not on the same scale as standard InfoNCE losses: with 10 negatives instead of 63, chance level is log 11 ≈ 2.40 rather than log 64 ≈ 4.16.

**Known issue (fixed in the notebook source after the run):** the original `hard_negative_infonce_loss` chose the 10 hardest captions per image and then reused that mask, transposed, for the text→image term. Captions were therefore not contrasted with *their own* hardest images. The fixed version selects negatives separately in each direction; `tests/test_losses.py` checks it against a hand-written reference.

### Intermediate Fusion Variant

A `FusionCLIPModel` lets image and text features attend to each other via one `TransformerEncoderLayer` before producing final embeddings — testing the Week 1 claim that late fusion was the right choice for this project's scale. Trained on a 20,000-pair subset (3 epochs) rather than the full dataset, to control cost.

---

## Assignment

Trained hard-negative fine-tuning (3 epochs) and an intermediate fusion model (3 epochs, subset), then compared both against the Week 5 standard/late-fusion baseline.

---

## Key Results

**Hard Negative training loss:**

| Epoch | Avg Loss |
|---|---|
| 1 | 1.2998 |
| 2 | 1.0783 |
| 3 | 0.8909 |

**Recall@K comparison:**

| Model | I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 |
|---|---|---|---|---|---|---|
| Standard (late fusion) | 0.163 | 0.669 | 0.821 | 0.144 | 0.684 | 0.841 |
| Hard Negative | 0.189 | 0.833 | 0.946 | 0.176 | 0.855 | 0.954 |
| Intermediate Fusion | 0.010 | 0.040 | 0.100 | 0.010 | 0.040 | 0.100 |

All numbers pulled directly from `Notebooks/SOS_endterm_weeks5-8.ipynb`, Cell 9 (HN loss per epoch) and Cell 14 (Recall@K for all models). Recall@K is measured on training rows with duplicated images (see Week 5, Known issues). The fusion model was evaluated on only the first 100 rows (20 images × 5 captions), where chance level is R@1 = 0.01, R@5 = 0.05, R@10 = 0.10, so its result is at chance.

---

## Reflection Questions

**Q1: Why did hard negatives improve every metric?** (Here, against the shorter-trained standard model. The later equal-epochs control found no gain, but at a much lower temperature, τ ≈ 0.03, where the two losses are almost the same.)
Forcing the model to distinguish the *most confusing* negatives, rather than easy random ones, gives a much stronger gradient signal once the model has already learned coarse discrimination. Two caveats apply: the hard-negative model also trained 3 epochs longer, and it reached a lower temperature (τ ≈ 0.26 against 0.36), so the gain cannot be attributed to hard-negative mining alone.

**Q2: Why did intermediate fusion perform at random chance?**
Undertraining (a 20K subset, 3 epochs) is one reason. A closer look shows the experiment as built cannot really answer the late-vs-intermediate question:
1. **Train/test mismatch.** In training, each image is fused only with its *own* caption, and the in-batch negatives compare embeddings that were each fused with a different partner. At evaluation, every (image, caption) candidate pair is fused together, a setting the model never saw in training.
2. **Shortcut.** Because an image and its caption pass through the fusion layer together, their outputs can share pair-specific information. The Week 7 temperature study shows this: on a training batch, the fusion embeddings reach a loss of 0.019 at τ = 0.01, lower than any other model, yet retrieval is at chance.
3. **Temperature.** With the initialisation issue (Week 2), its τ stayed at ≈ 0.97, so the InfoNCE loss plateaued around 3.25.

So the result is best read as "this fusion design did not work", not as evidence that late fusion beats intermediate fusion. A fair test would score pairs with a cross-encoder head (for example image-text matching with mined negatives), trained the way it is evaluated.

---

**Notebook:** `Notebooks/SOS_endterm_weeks5-8.ipynb`, Cell 4 (`FusionCLIPModel`), Cell 6 (`hard_negative_infonce_loss`), Cell 9 (hard-negative training), Cell 11 (fusion training), and the Hard Negative / Fusion portions of Cells 14–16 (evaluation, loss curves, t-SNE).

## Conclusion & Next Steps

Hard-negative fine-tuning gave the best numbers, with the caveats above (extra epochs, training-set evaluation). The fusion experiment produced chance-level retrieval, for the design reasons listed in Q2. It is a negative result, but not a measurement of late vs intermediate fusion.

In **Week 7**, the hard-negative model is analyzed further: error cases, temperature sensitivity, and a frozen-backbone comparison.
