"""A better training recipe than the notebook's, with the same model, loss, split and Recall@K as rerun_heldout.py.

Changes: random crops and horizontal flips, batches of 128 pairs, AdamW with weight decay, a lower learning rate for the
pretrained backbones than for the projection heads, warm-up and cosine decay. After every epoch the model is scored on
the 1,014 validation images; the epoch with the highest sum of the six Recall@K values is kept, and only that model is
scored on the test images.

    python heldout/train_improved.py --data DIR --seed 0

DIR must already be prepared with `rerun_heldout.py prepare`. Training resumes from the last finished epoch.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import rerun_heldout as base
import torch
import torch.nn.functional as F

EPOCHS = 8
BATCH = 128
WARMUP = 500


def augment(images):
    """Random crop of 50-100% of the area (aspect ratio 3/4 to 4/3), resized back, with a flip half of the time."""
    n, device = len(images), images.device
    area = torch.empty(n, device=device).uniform_(0.5, 1)
    ratio = torch.empty(n, device=device).uniform_(math.log(3 / 4), math.log(4 / 3)).exp()
    width, height = (area * ratio).sqrt().clamp(max=1), (area / ratio).sqrt().clamp(max=1)
    x = (torch.rand(n, device=device) * 2 - 1) * (1 - width)
    y = (torch.rand(n, device=device) * 2 - 1) * (1 - height)
    flip = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    zero = torch.zeros_like(x)
    theta = torch.stack([torch.stack([width * flip, zero, x], 1), torch.stack([zero, height, y], 1)], 1)
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)


def score(model, data, split, limit=None):
    images, texts, owner = base.encode(model, data, data.image_ids(split)[:limit])
    return base.recall(images @ texts.T, owner)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=base.HERE)
    parser.add_argument("--max-steps", type=int, help="stop every epoch early, for a quick check")
    args = parser.parse_args()

    base.BATCH = BATCH
    defs = base.notebook_definitions()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    data = base.Data(args.data, device)
    pairs = data.pairs("train")
    folder = args.data / f"improved_seed{args.seed}{'_check' if args.max_steps else ''}"
    folder.mkdir(exist_ok=True)

    torch.manual_seed(args.seed)
    model = defs["CLIPModel"](embed_dim=256).to(device)
    # Weight decay on weight matrices only; the projection heads learn faster than the pretrained backbones.
    groups = {}
    for name, p in model.named_parameters():
        rate = 5e-4 if "projection" in name or name == "temperature" else 5e-5 if "text" in name else 1e-4
        groups.setdefault((rate, 0.05 if p.ndim > 1 else 0.0), []).append(p)
    optimiser = torch.optim.AdamW([{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()])
    steps = min(len(pairs) // BATCH, args.max_steps or 10**9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min(
        (s + 1) / WARMUP, 0.5 * (1 + math.cos(math.pi * min(1, s / (steps * EPOCHS))))))
    scaler = torch.amp.GradScaler("cuda")

    last, best = folder / "last.pt", folder / "best.pt"
    history = []
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
    for epoch in range(len(history), EPOCHS):
        torch.manual_seed(args.seed * 1000 + epoch)
        order = np.random.default_rng([args.seed, 99, epoch]).permutation(len(pairs))[:steps * BATCH]
        model.train()
        total, start = 0.0, time.time()
        for step, (pixels, captions) in enumerate(data.batches(pairs, order), 1):
            with torch.autocast("cuda", dtype=torch.float16):
                images, texts, temperature = model(augment(data.to_input(pixels)), captions)
            loss = defs["infonce_loss"](images.float(), texts.float(), temperature)
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            total += loss.detach()
            if step % 100 == 0:
                print(f"epoch {epoch + 1} step {step}/{steps} loss {total.item() / step:.4f} "
                      f"{step / (time.time() - start):.1f} it/s", flush=True)
        val = score(model, data, "val")
        history.append({"loss": round(total.item() / steps, 4), "val": val})
        print(f"epoch {epoch + 1}", json.dumps(history[-1]), flush=True)
        if sum(val.values()) >= max(sum(h["val"].values()) for h in history):
            torch.save(model.state_dict(), best)
        torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                    "scheduler": scheduler.state_dict(), "history": history}, folder / "last.tmp")
        os.replace(folder / "last.tmp", last)

    model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    totals = [sum(h["val"].values()) for h in history]
    result = {"best_epoch": max(range(EPOCHS), key=lambda i: (totals[i], i)) + 1, "history": history,
              "test": score(model, data, "test"), "train_images": score(model, data, "train", 1000),
              "temperature": round(model.temperature.exp().item(), 4)}
    print(json.dumps(result), flush=True)
    if not args.max_steps:
        (args.out / f"improved_seed{args.seed}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
