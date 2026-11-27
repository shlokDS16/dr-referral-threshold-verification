"""Unit tests for the score-bank head and metrics (SCOREBANK-SPEC s.9 check 4). CPU only, seconds.
Run: python -m pytest -q "<PROJECT_ROOT>/shared/scorebank/src/test_sb_common.py"
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sb_common as C  # noqa: E402


def test_head_monotone_and_prior_init():
    prior = C.prior_logits(np.array([0] * 50 + [1] * 10 + [2] * 20 + [3] * 10 + [4] * 10))
    h = C.CoralHead(8, prior)
    b = h.biases().detach().numpy()
    assert np.all(np.diff(b) < 0), "biases must decrease (cut-points t = -b increase)"
    assert np.allclose(b, prior, atol=1e-4), "initial biases equal the prior cumulative logits"
    h.raw_gap.data = torch.tensor([-20.0, 5.0, -3.0])  # any raw value keeps the order
    assert np.all(np.diff(h.biases().detach().numpy()) < 0)


def test_hand_computed_probs():
    s = 0.3
    t = np.array([-1.0, 0.5, 1.5, 2.5])
    lg = torch.tensor([s - t], dtype=torch.float32)
    p = C.coral_probs(lg).numpy()[0]
    sig = lambda v: 1 / (1 + math.exp(-v))
    P = [sig(s - tk) for tk in t]
    exp = [1 - P[0], P[0] - P[1], P[1] - P[2], P[2] - P[3], P[3]]
    assert np.allclose(p, exp, atol=1e-6) and abs(p.sum() - 1) < 1e-6


def test_initial_loss_equals_prior_bce():
    y = np.array([0] * 50 + [1] * 10 + [2] * 20 + [3] * 10 + [4] * 10)
    prior = C.prior_logits(y)
    lg = torch.tensor(prior, dtype=torch.float32).repeat(len(y), 1)  # z = 0
    loss = float(C.coral_loss(lg, torch.tensor(y)))
    pk = np.array([(y >= k).mean() for k in range(1, 5)])
    bce = -(pk * np.log(pk) + (1 - pk) * np.log(1 - pk)).sum()
    assert abs(loss - bce / 4) < 1e-3  # mean over the 4 cumulative events


def test_auc_ties_and_qwk():
    assert abs(C.auc([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9]) - 0.875) < 1e-9  # one tie counts 1/2
    assert C.qwk([0, 1, 2, 3, 4], [0, 1, 2, 3, 4]) == 1.0
    assert abs(C.qwk([0, 0, 4, 4], [4, 4, 0, 0]) - (-1.0)) < 1e-9


def test_m_sel_macro():
    z = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], float)
    y = np.array([0, 1, 2, 3, 4, 4, 3, 2, 1, 0])
    ds = np.array(["a"] * 5 + ["b"] * 5)
    assert abs(C.m_sel(z, y, ds) - 0.5) < 1e-9  # dataset a: 1.0, dataset b: 0.0


def test_head_fp32_under_autocast():
    if not torch.cuda.is_available():
        return
    h = C.CoralHead(16, [1.0, 0.0, -1.0, -2.0]).cuda()
    f = torch.randn(256, 16, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z, lg = h(f)
    assert z.dtype == torch.float32 and lg.dtype == torch.float32
    assert len(torch.unique(z)) > 0.9 * len(z)


def test_cosine_floor():
    assert abs(C.cosine_lr(99, 100, 5, 0.1) - 0.1) < 0.01 and C.cosine_lr(0, 100, 5) == 0.2
