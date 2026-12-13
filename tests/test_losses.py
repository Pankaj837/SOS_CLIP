"""Unit tests for the contrastive losses, read straight from the notebooks (CPU only, no dataset needed)."""

import ast
import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ["Notebooks/SOS_midterm_weeks1-4.ipynb", "Notebooks/SOS_endterm_weeks5-8.ipynb"]


def function_sources(notebook: str, name: str) -> list[str]:
    """Every top-level definition of `name` in the notebook's code cells, in order."""
    found = []
    for cell in json.loads((ROOT / notebook).read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if f"def {name}(" not in src:
            continue
        found += [ast.get_source_segment(src, n) for n in ast.parse(src).body
                  if isinstance(n, ast.FunctionDef) and n.name == name]
    return found


def load(notebook: str, name: str):
    ns = {"torch": torch, "F": F}
    exec(function_sources(notebook, name)[-1], ns)  # the last definition is the one in effect
    return ns[name]


@pytest.fixture(params=NOTEBOOKS)
def infonce(request):
    return load(request.param, "infonce_loss")


@pytest.fixture(params=NOTEBOOKS)
def hard_negative(request):
    return load(request.param, "hard_negative_infonce_loss")


def random_pairs(n=16, d=32, noise=0.5, seed=0):
    g = torch.Generator().manual_seed(seed)
    img = torch.randn(n, d, generator=g)
    txt = img + noise * torch.randn(n, d, generator=g)
    return F.normalize(img, dim=-1), F.normalize(txt, dim=-1)


def log_tau(tau):
    # the notebooks store the temperature as a log and divide the logits by temperature.exp()
    return torch.tensor(float(tau)).log()


def test_hard_negative_loss_is_identical_in_both_notebooks():
    defs = {src for nb in NOTEBOOKS for src in function_sources(nb, "hard_negative_infonce_loss")}
    assert len(defs) == 1


def test_infonce_uniform_similarities_give_log_n(infonce):
    n = 64
    emb = F.normalize(torch.ones(n, 8), dim=-1)  # every pair equally similar
    assert infonce(emb, emb, log_tau(0.07)).item() == pytest.approx(math.log(n), rel=1e-5)


def test_infonce_is_symmetric_and_rewards_alignment(infonce):
    img, txt = random_pairs()
    loss = infonce(img, txt, log_tau(0.07))
    assert infonce(txt, img, log_tau(0.07)).item() == pytest.approx(loss.item(), rel=1e-6)
    assert infonce(img, img, log_tau(0.07)).item() < loss.item()  # perfectly aligned pairs score better
    assert loss.item() < math.log(img.shape[0])  # correlated pairs beat chance


def test_hard_negative_with_all_negatives_equals_infonce(infonce, hard_negative):
    img, txt = random_pairs()
    n = img.shape[0]
    expected = infonce(img, txt, log_tau(0.1)).item()
    assert hard_negative(img, txt, log_tau(0.1), top_k=n - 1).item() == pytest.approx(expected, rel=1e-5)


def test_hard_negative_is_symmetric_in_the_two_modalities(hard_negative):
    # Swapping images and captions must give the same loss. The original version failed this: it reused the
    # image-side hard-negative selection for the text->image term instead of selecting per caption.
    img, txt = random_pairs(n=32, noise=1.0)
    a = hard_negative(img, txt, log_tau(0.07), top_k=5).item()
    b = hard_negative(txt, img, log_tau(0.07), top_k=5).item()
    assert a == pytest.approx(b, rel=1e-6)


def test_hard_negative_keeps_exactly_the_hardest_negatives(hard_negative):
    img, txt = random_pairs(n=12, noise=1.0, seed=3)
    tau, k = 0.2, 3
    logits = img @ txt.T / tau
    sim = img @ txt.T

    def manual(lg, s):
        losses = []
        for i in range(12):
            negs = [j for j in range(12) if j != i]
            hardest = sorted(negs, key=lambda j: -s[i, j].item())[:k]
            keep = torch.tensor([i] + hardest)
            losses.append(-torch.log_softmax(lg[i, keep], dim=0)[0])
        return torch.stack(losses).mean()

    expected = (manual(logits, sim) + manual(logits.T, sim.T)) / 2
    assert hard_negative(img, txt, log_tau(tau), top_k=k).item() == pytest.approx(expected.item(), rel=1e-5)


def test_hard_negative_backpropagates(hard_negative):
    img, txt = random_pairs()
    img.requires_grad_(True)
    temperature = torch.nn.Parameter(log_tau(0.07))
    hard_negative(img, txt, temperature).backward()
    assert torch.isfinite(img.grad).all() and torch.isfinite(temperature.grad)
