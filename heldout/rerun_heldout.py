"""Re-run of the project's retrieval experiments with a proper held-out test set.

The notebook evaluated Recall@K on rows it had trained on. This script repeats its recipe (the model and loss
definitions are read from the notebook, not copied) with the Karpathy split of Flickr30k: 29,000 training images,
1,014 validation images and 1,000 test images. Recall@K follows the standard protocol: each test image is ranked
against all 5,000 test captions (any of its 5 captions counts), and each caption against all 1,000 images.

Variants, per seed:
  standard         symmetric InfoNCE, 5 epochs
  hard_negative    + 3 epochs of hard-negative InfoNCE, started from `standard`
  more_standard    + 3 epochs of plain InfoNCE with the same optimiser settings (control for the extra training)
  frozen           only the projection heads are trained, 3 epochs

    python heldout/rerun_heldout.py prepare --data DIR
    python heldout/rerun_heldout.py train --data DIR --seed 0

DIR holds flickr30k-images.zip and flickr_annotations_30k.csv from https://huggingface.co/datasets/nlphuji/flickr30k.
Training resumes from the last finished epoch.
"""
import argparse
import csv
import io
import json
import os
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from PIL import Image
from transformers import DistilBertModel, DistilBertTokenizer

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parent / "Notebooks" / "SOS_endterm_weeks5-8.ipynb"
SIZE = 224
BATCH = 64


def notebook_definitions():
    """CLIPModel, infonce_loss and hard_negative_infonce_loss exactly as in the notebook."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    ns = {"nn": nn, "F": F, "torch": torch, "models": models,
          "DistilBertModel": DistilBertModel, "DistilBertTokenizer": DistilBertTokenizer}
    for i in (1, 2, 3, 6):
        exec(compile(code[i], f"notebook cell {i}", "exec"), ns)
    return ns


def read_annotations(data):
    csv.field_size_limit(10**7)
    with open(data / "flickr_annotations_30k.csv", encoding="utf-8", newline="") as f:
        return [(r["filename"], r["split"], json.loads(r["raw"])) for r in csv.DictReader(f)]


def prepare(data):
    """Resize every image as the notebook does, Resize((224, 224)), and store the pixels as uint8."""
    rows = read_annotations(data)
    tmp = data / "images_224.tmp"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(rows), 3, SIZE, SIZE))
    archive = zipfile.ZipFile(data / "flickr30k-images.zip")
    names = {os.path.basename(n): n for n in archive.namelist() if n.endswith(".jpg") and "__MACOSX" not in n}
    lock = threading.Lock()

    def one(i):
        with lock:
            raw = archive.read(names[rows[i][0]])
        img = Image.open(io.BytesIO(raw)).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        out[i] = np.asarray(img).transpose(2, 0, 1)

    start = time.time()
    with ThreadPoolExecutor(6) as pool:
        for lo in range(0, len(rows), 1000):
            list(pool.map(one, range(lo, min(lo + 1000, len(rows)))))
            out.flush()
            print(f"{lo + 1000}/{len(rows)} images, {time.time() - start:.0f} s", flush=True)
    out = None  # unmap, so that Windows allows the rename
    os.replace(tmp, data / "images_224.npy")


class Data:
    def __init__(self, data, device):
        self.rows = read_annotations(data)
        self.images = np.load(data / "images_224.npy", mmap_mode="r")
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def image_ids(self, split):
        return [i for i, r in enumerate(self.rows) if r[1] == split]

    def pairs(self, split):
        return [(i, str(c)) for i in self.image_ids(split) for c in self.rows[i][2]]

    def pixels(self, ids):
        return torch.from_numpy(np.stack([self.images[i] for i in ids]))

    def to_input(self, uint8):
        return (uint8.to(self.device, non_blocking=True).float() / 255 - self.mean) / self.std

    def batches(self, pairs, order):
        """Yield (pixels, captions) batches; a thread reads ahead so that the GPU does not wait for the disk."""
        queue = Queue(maxsize=8)

        def read():
            try:
                for lo in range(0, len(order) - BATCH + 1, BATCH):  # drop_last, as in the notebook
                    chosen = [pairs[j] for j in order[lo:lo + BATCH]]
                    queue.put((self.pixels([i for i, _ in chosen]), [c for _, c in chosen]))
                queue.put(None)
            except Exception as error:  # hand it to the training loop, which would otherwise wait forever
                queue.put(error)

        threading.Thread(target=read, daemon=True).start()
        while (item := queue.get()) is not None:
            if isinstance(item, Exception):
                raise item
            yield item


def recall(sim, owner):
    """sim: images x captions; owner[j] is the row of the image that caption j describes."""
    own = owner[None, :] == torch.arange(sim.shape[0])[:, None]
    result = {}
    ranked = own.gather(1, sim.argsort(dim=1, descending=True))
    best_image = sim.T.argsort(dim=1, descending=True)
    for k in (1, 5, 10):
        result[f"i2t_r{k}"] = round(ranked[:, :k].any(1).double().mean().item(), 4)
        result[f"t2i_r{k}"] = round((best_image[:, :k] == owner[:, None]).any(1).double().mean().item(), 4)
    return result


@torch.no_grad()
def encode(model, data, ids):
    model.eval()
    captions = [(row, str(c)) for row, i in enumerate(ids) for c in data.rows[i][2]]
    with torch.autocast("cuda", dtype=torch.float16):
        images = [model.image_encoder(data.to_input(data.pixels(ids[lo:lo + 128]))).float().cpu()
                  for lo in range(0, len(ids), 128)]
        texts = [model.text_encoder([c for _, c in captions[lo:lo + 256]], data.device).float().cpu()
                 for lo in range(0, len(captions), 256)]
    owner = torch.tensor([row for row, _ in captions])
    return F.normalize(torch.cat(images), dim=-1), F.normalize(torch.cat(texts), dim=-1), owner


def evaluate(model, data):
    result = {}
    # The same number of training images, to show how much the training images flatter the score.
    for name, ids in (("test", data.image_ids("test")), ("train_images", data.image_ids("train")[:1000])):
        images, texts, owner = encode(model, data, ids)
        result[name] = recall(images @ texts.T, owner)
    result["temperature"] = round(model.temperature.exp().item(), 4)
    return result


def train_stage(name, model, loss_fn, optimiser, scheduler, epochs, data, pairs, seed, folder):
    path = folder / f"{name}.pt"
    done, losses = 0, []
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        done, losses = state["epoch"], state["losses"]
        if done < epochs:
            optimiser.load_state_dict(state["optimiser"])
            scheduler.load_state_dict(state["scheduler"])
        print(f"{name}: resuming after epoch {done}", flush=True)
    scaler = torch.amp.GradScaler("cuda")
    stage_seed = seed * 1000 + sum(map(ord, name))
    for epoch in range(done, epochs):
        torch.manual_seed(stage_seed + epoch)
        order = np.random.default_rng([stage_seed, epoch]).permutation(len(pairs))
        model.train()
        total, steps, start = 0.0, 0, time.time()
        for pixels, captions in data.batches(pairs, order):
            with torch.autocast("cuda", dtype=torch.float16):
                images, texts, temperature = model(data.to_input(pixels), captions)
            loss = loss_fn(images.float(), texts.float(), temperature)
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            total += loss.detach()
            steps += 1
            if steps % 200 == 0:
                print(f"{name} epoch {epoch + 1} step {steps} loss {total.item() / steps:.4f} "
                      f"{steps / (time.time() - start):.1f} it/s", flush=True)
        scheduler.step()
        losses.append(round(total.item() / steps, 4))
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch + 1, "losses": losses}, tmp)
        os.replace(tmp, path)
    return losses


def train_frozen(model, loss_fn, data, pairs, seed):
    """Frozen backbones in eval mode always give the same features, so compute them once and train the heads."""
    model.eval()
    ids = data.image_ids("train")
    row = {i: r for r, i in enumerate(ids)}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        image_features = torch.cat([model.image_encoder.backbone(data.to_input(data.pixels(ids[lo:lo + 128])))
                                    .flatten(1).float().cpu() for lo in range(0, len(ids), 128)]).to(data.device)
        text_features = []
        for lo in range(0, len(pairs), 256):
            tokens = model.text_encoder.tokenizer([c for _, c in pairs[lo:lo + 256]], return_tensors="pt",
                                                  padding=True, truncation=True, max_length=128).to(data.device)
            text_features.append(model.text_encoder.backbone(**tokens).last_hidden_state[:, 0].float().cpu())
        text_features = torch.cat(text_features).to(data.device)
    image_row = torch.tensor([row[i] for i, _ in pairs], device=data.device)
    heads = [*model.image_encoder.projection.parameters(), *model.text_encoder.projection.parameters(),
             model.temperature]
    optimiser = torch.optim.Adam(heads, lr=1e-3)
    losses = []
    for epoch in range(3):
        order = torch.from_numpy(np.random.default_rng([seed, 77, epoch]).permutation(len(pairs))).to(data.device)
        total, steps = 0.0, 0
        for lo in range(0, len(order) - BATCH + 1, BATCH):
            j = order[lo:lo + BATCH]
            images = F.normalize(model.image_encoder.projection(image_features[image_row[j]]), dim=-1)
            texts = F.normalize(model.text_encoder.projection(text_features[j]), dim=-1)
            loss = loss_fn(images, texts, model.temperature)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.detach()
            steps += 1
        losses.append(round(total.item() / steps, 4))
    return losses


def train(data_dir, seed, out):
    defs = notebook_definitions()
    infonce, hard_negative = defs["infonce_loss"], defs["hard_negative_infonce_loss"]
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    data = Data(data_dir, device)
    pairs = data.pairs("train")
    folder = data_dir / f"seed{seed}"
    folder.mkdir(exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"results_seed{seed}.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    print(f"seed {seed}: {len(pairs)} training pairs", flush=True)

    def new_model():
        torch.manual_seed(seed)
        return defs["CLIPModel"](embed_dim=256).to(device)

    def record(name, model, losses):
        results[name] = {"epoch_losses": losses, **evaluate(model, data)}
        path.write_text(json.dumps(results, indent=2) + "\n")
        print(name, json.dumps(results[name]), flush=True)

    if "frozen" not in results:
        model = new_model()
        record("frozen", model, train_frozen(model, infonce, data, pairs, seed))
        del model
        torch.cuda.empty_cache()

    model = new_model()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimiser, step_size=3, gamma=0.5)
    losses = train_stage("standard", model, infonce, optimiser, scheduler, 5, data, pairs, seed, folder)
    if "standard" not in results:
        record("standard", model, losses)
    start = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for name, loss_fn in (("hard_negative", hard_negative), ("more_standard", infonce)):
        if name in results:
            continue
        model.load_state_dict(start)
        optimiser = torch.optim.Adam(model.parameters(), lr=5e-5)
        scheduler = torch.optim.lr_scheduler.StepLR(optimiser, step_size=2, gamma=0.5)
        record(name, model, train_stage(name, model, loss_fn, optimiser, scheduler, 3, data, pairs, seed, folder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["prepare", "train"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    sys.exit(prepare(args.data) if args.command == "prepare" else train(args.data, args.seed, args.out))
