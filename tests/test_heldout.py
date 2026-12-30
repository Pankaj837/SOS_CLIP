"""Tests for the held-out evaluation: the Recall@K code, and that README and Week8 quote the saved results."""
import importlib.util
import json
import statistics
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = sorted((ROOT / "heldout").glob("results_seed*.json"))
IMPROVED = sorted((ROOT / "heldout").glob("improved_seed*.json"))
METRICS = ("i2t_r1", "i2t_r5", "i2t_r10", "t2i_r1", "t2i_r5", "t2i_r10")


@pytest.fixture(scope="module")
def rerun():
    pytest.importorskip("transformers")
    pytest.importorskip("torchvision")
    spec = importlib.util.spec_from_file_location("rerun_heldout", ROOT / "heldout" / "rerun_heldout.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def recall(rerun):
    return rerun.recall


def test_a_read_error_reaches_the_training_loop(rerun, monkeypatch):
    def broken_disk(self, ids):
        raise OSError("disk error")

    monkeypatch.setattr(rerun.Data, "pixels", broken_disk)
    data = object.__new__(rerun.Data)
    with pytest.raises(OSError, match="disk error"):
        next(data.batches([("1.jpg", "a caption")] * rerun.BATCH, range(rerun.BATCH)))


def test_recall_matches_a_hand_count(recall):
    generator = torch.Generator().manual_seed(0)
    images, per_image = 40, 5
    owner = torch.arange(images).repeat_interleave(per_image)
    sim = torch.randn(images, images * per_image, generator=generator)
    sim += 1.5 * (owner[None, :] == torch.arange(images)[:, None])
    got = recall(sim, owner)
    for k in (1, 5, 10):
        i2t = sum(any(owner[j] == i for j in sim[i].topk(k).indices) for i in range(images)) / images
        t2i = sum(owner[j] in sim[:, j].topk(k).indices for j in range(images * per_image)) / (images * per_image)
        assert got[f"i2t_r{k}"] == pytest.approx(i2t, abs=1e-4)
        assert got[f"t2i_r{k}"] == pytest.approx(t2i, abs=1e-4)


def test_perfect_and_worst_similarity(recall):
    owner = torch.arange(20).repeat_interleave(5)
    match = (owner[None, :] == torch.arange(20)[:, None]).float()
    assert set(recall(match, owner).values()) == {1.0}
    assert set(recall(-match, owner).values()) == {0.0}


@pytest.mark.parametrize("page", ["README.md", "Week8/Week8.md"])
def test_the_tables_are_the_mean_of_the_saved_runs(page):
    assert len(RESULTS) == len(IMPROVED) == 3
    runs = [json.loads(p.read_text()) for p in RESULTS]
    variants = {v: [r[v] for r in runs] for v in ("standard", "hard_negative", "more_standard", "frozen")}
    variants["improved"] = [json.loads(p.read_text()) for p in IMPROVED]
    text = (ROOT / page).read_text(encoding="utf-8")
    for variant, results in variants.items():
        cells = [f"{100 * statistics.mean(r['test'][m] for r in results):.1f}" for m in METRICS]
        cells.append(f"{100 * statistics.mean(r['train_images']['i2t_r1'] for r in results):.1f}")
        row = next(line for line in text.splitlines() if f"<!-- {variant} -->" in line)
        assert [c.strip(" *") for c in row.split("|")[2:9]] == cells
