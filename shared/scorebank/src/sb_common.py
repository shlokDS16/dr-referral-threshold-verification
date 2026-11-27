"""FR score bank: shared pieces for training and scoring (data roles, datasets, model, CORAL head, metrics).

Code reuse (cited, adapted, read-only originals):
  - step-deterministic sample stream and fundus augmentation: `<HOME>\\Downloads\\NRDI review paper\\analysis\\train\\pipeline.py`
    (StepBatchSampler, augment); here applied to the 448 JPEG crop cache.
  - RETFound checkpoint filtering and weights_only load: `...\\NRDI review paper\\analysis\\train\\modelzoo.py` (_load_ckpt, build_model).
No npj run result is used. Config: `shared/scorebank/scorebank_config.json` (frozen with the spec).
"""
from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter

SB = Path(__file__).resolve().parents[1]
CFG_PATH = SB / "scorebank_config.json"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
K = 5


def load_cfg():
    return json.loads(CFG_PATH.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- index and roles
def load_index():
    """All 42,500 rows (open + credentialed) joined to the crop cache and to the duplicate-screen exclusions.
    Never printed row-wise."""
    a = pd.read_csv(SB / "data_index.csv", dtype=str)
    b = pd.read_csv(SB / "data_restricted" / "data_index_restricted.csv", dtype=str)
    ma = pd.read_csv(SB / "cache" / "cache_manifest_open.csv", dtype=str)
    mb = pd.read_csv(SB / "data_restricted" / "cache_manifest_restricted.csv", dtype=str)
    d = pd.concat([a, b], ignore_index=True)
    m = pd.concat([ma, mb], ignore_index=True)
    m = m[m.ok == "1"].drop_duplicates(["dataset", "image_id"], keep="last")[["dataset", "image_id", "cache_path", "ok"]]
    d = d.merge(m, on=["dataset", "image_id"], how="left")
    d["icdr_grade"] = pd.to_numeric(d["icdr_grade"], errors="coerce")
    d["gradable"] = d["gradable"].map({"True": True, "False": False})
    d["train_excluded"] = False
    ex = SB / "data_restricted" / "train_exclusions.csv"  # written by dup_screen.py (source-side twins); may hold BRSET ids
    if ex.exists():
        e = pd.read_csv(ex, dtype=str)
        key = set(zip(e.dataset, e.image_id))
        d["train_excluded"] = [(x, y) in key for x, y in zip(d.dataset, d.image_id)]
    return d


def assign_roles(d, design, fold=None):
    """split_role per image: train / select / internal_test / external / oof.
    Fixed-split designs use official splits from the config. CV designs (D4) use the frozen fold file: the held-out fold's
    rows are `oof` (scored, never trained or selected on); within the other folds, 10 % of patients (RandomState(1000+fold))
    are `select`, the rest `train`. Every other dataset is `external`."""
    roles = pd.Series("external", index=d.index)
    if "cv" in design:
        cv = design["cv"]
        f = pd.read_csv(SB / "data_restricted" / cv["folds_file"], dtype=str)
        fmap = dict(zip(f.image_id, f.fold.astype(int)))
        m = d.dataset == cv["dataset"]
        fd = d.loc[m, "image_id"].map(fmap)
        if fd.isna().any():
            raise RuntimeError("fold file does not cover the CV dataset")
        tr_pat = np.array(sorted(d.loc[m & (fd != fold).reindex(d.index, fill_value=False), "patient_id"].unique()))
        rs = np.random.RandomState(1000 + int(fold))
        sel_pat = set(rs.choice(tr_pat, size=int(round(cv["select_frac"] * len(tr_pat))), replace=False))
        idx = d.index[m]
        for i, fv in zip(idx, fd.values):
            if fv == fold:
                roles[i] = "oof"
            else:
                roles[i] = "select" if d.at[i, "patient_id"] in sel_pat else "train"
        return roles
    for role in ("train", "select", "internal_test"):
        for ds, splits in design.get(role, {}).items():
            mm = (d.dataset == ds) & d.official_split.isin(splits)
            roles[mm] = role
    return roles


def train_rows(d, roles, role):
    """Rows usable for the loss or selection: role match, ICDR 0-4 present, crop cached, not removed by the duplicate screen
    (removal applies to source-side rows only; targets are never removed)."""
    m = (roles == role) & d.icdr_grade.notna() & (d.ok == "1") & ~d.train_excluded
    return d[m].reset_index(drop=True)


def m_sel(z, y, ds):
    """Selection metric (SCOREBANK-SPEC s.6): macro average over select datasets of the mean over k = 1..4 of the AUC of the
    score against 1[y >= k]. AUCs undefined in a dataset (a class absent) are skipped."""
    vals = []
    for name in pd.unique(ds):
        m = ds == name
        a = [auc(y[m] >= k, z[m]) for k in range(1, K)]
        a = [v for v in a if np.isfinite(v)]
        if a:
            vals.append(np.mean(a))
    return float(np.mean(vals)) if vals else float("nan")


# ----------------------------------------------------------------------------- augmentation and loading
def augment(img, rng, strength=0.6):
    """Adapted from NRDI pipeline.augment (flips, free rotation, 0.85-1 crop, colour, blur, noise, JPEG)."""
    s = strength
    if rng.rand() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.rand() < 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    img = img.rotate(float(rng.uniform(0, 360)), resample=Image.BILINEAR)
    w, h = img.size
    sc = rng.uniform(0.85, 1.0)
    cw, ch = int(w * sc), int(h * sc)
    x0, y0 = int(rng.randint(0, w - cw + 1)), int(rng.randint(0, h - ch + 1))
    img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.BILINEAR)
    for enh in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color, ImageEnhance.Sharpness):
        img = enh(img).enhance(float(1 + rng.uniform(-0.4, 0.4) * s))
    if rng.rand() < 0.3 * s:
        img = img.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.5, 2.0))))
    if rng.rand() < 0.3 * s:
        a = np.asarray(img).astype(np.float32) + rng.normal(0, 6 * s, (h, w, 3))
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if rng.rand() < 0.4 * s:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(rng.randint(30, 91)))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return img


class CacheDS(torch.utils.data.Dataset):
    """Item = (uint8 CHW tensor at `size`, grade, row index). Training items are augmented with an RNG keyed by
    (seed, draw_id), so a resumed run sees exactly the stream it would have seen."""

    def __init__(self, rows, size, train=False, seed=0, strength=0.6):
        self.paths = rows.cache_path.tolist()
        self.y = rows.icdr_grade.fillna(-1).astype(int).tolist()
        self.size, self.train, self.seed, self.strength = size, train, seed, strength

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, item):
        i, draw = item if isinstance(item, tuple) else (item, 0)
        img = Image.open(self.paths[i]).convert("RGB")
        if self.train:
            img = augment(img, np.random.RandomState((self.seed * 7919 + draw) % (2**32 - 1)), self.strength)
        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img, dtype=np.uint8).transpose(2, 0, 1).copy())
        return x, self.y[i], i


class StepBatchSampler:
    """Adapted from NRDI pipeline.StepBatchSampler: global step s -> batch of (index, draw_id); epoch e permutation
    RandomState(seed*1009+e)."""

    def __init__(self, n, batch, seed, total_steps, start_step=0):
        self.n, self.batch, self.seed, self.total, self.start = n, batch, seed, total_steps, start_step
        self._perm = {}

    def _idx(self, g):
        e, k = divmod(g, self.n)
        if e not in self._perm:
            self._perm = {e: np.random.RandomState(self.seed * 1009 + e).permutation(self.n)}
        return int(self._perm[e][k])

    def __iter__(self):
        for s in range(self.start, self.total):
            yield [(self._idx(s * self.batch + j), s * self.batch + j) for j in range(self.batch)]

    def __len__(self):
        return max(0, self.total - self.start)


class WeightedStepSampler(StepBatchSampler):
    """D4: each epoch draws `per_epoch` items with replacement, P(item) proportional to n_c^(-1/2) of its grade
    (square-root class balancing); epoch e uses RandomState(seed*1009+e)."""

    def __init__(self, y, batch, seed, total_steps, per_epoch, start_step=0):
        super().__init__(per_epoch, batch, seed, total_steps, start_step)
        y = np.asarray(y)
        cnt = np.bincount(y, minlength=K).astype(float)
        w = cnt[y] ** -0.5
        self.p = w / w.sum()
        self.N = len(y)

    def _idx(self, g):
        e, k = divmod(g, self.n)
        if e not in self._perm:
            self._perm = {e: np.random.RandomState(self.seed * 1009 + e).choice(self.N, size=self.n, replace=True, p=self.p)}
        return int(self._perm[e][k])

    def effective_prior(self):
        return self.p


def prep(x, device):
    x = x.to(device, non_blocking=True).float().div_(255.0)
    return (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)


# ----------------------------------------------------------------------------- model
class CoralHead(nn.Module):
    """Rank-consistent ordinal head (Cao, Mirjalili, Raschka 2020, CORAL) on one shared score z = w.f.
    Cumulative logit_k = z + b_k, k = 1..4 for P(grade >= k). Biases are kept strictly decreasing by construction
    (b_k = b_1 - sum softplus(delta)), so cumulative probabilities are monotone for every image."""

    def __init__(self, d, prior=None):
        super().__init__()
        self.fc = nn.Linear(d, 1, bias=False)
        nn.init.normal_(self.fc.weight, 0.0, 1e-3)
        b = torch.zeros(K - 1) if prior is None else torch.tensor(prior, dtype=torch.float32)
        self.b1 = nn.Parameter(b[:1].clone())
        gaps = (b[:-1] - b[1:]).clamp(min=1e-2)
        self.raw_gap = nn.Parameter(torch.log(torch.expm1(gaps)))

    def biases(self):
        return torch.cat([self.b1, self.b1 - torch.cumsum(F.softplus(self.raw_gap), 0)])

    def forward(self, f):
        with torch.autocast("cuda", enabled=False):  # head in fp32 (red-team M1): no bf16 ties in score / logits
            z = self.fc(f.float()).squeeze(1)
            return z, z[:, None] + self.biases()[None, :]


class Grader(nn.Module):
    def __init__(self, trunk, d, prior):
        super().__init__()
        self.trunk, self.head = trunk, CoralHead(d, prior)

    def forward(self, x):
        return self.head(self.trunk(x))


def _load_retfound(path):
    try:
        import argparse
        with torch.serialization.safe_globals([argparse.Namespace]):  # RETFound stores its args as a Namespace
            return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception as e:  # noqa: BLE001
        if os.environ.get("RETFOUND_ALLOW_UNSAFE_UNPICKLE") == "1":
            return torch.load(path, map_location="cpu", weights_only=False)
        raise RuntimeError(f"weights_only load failed for {path}: {str(e)[:200]}") from e


def build_grader(bcfg, prior, grad_ckpt=False, load_weights=True):
    import timm
    kw = dict(num_classes=0, drop_path_rate=bcfg.get("drop_path", 0.0))
    if bcfg["kind"] == "timm":
        if "vit" in bcfg["timm_name"]:
            kw["img_size"] = bcfg["img"]
        trunk = timm.create_model(bcfg["timm_name"], pretrained=load_weights, pretrained_cfg_overlay=dict(file=bcfg["weights"]), **kw)
        info = {"missing_keys": []}
    else:  # RETFound MAE ViT-L/16
        trunk = timm.create_model(bcfg["timm_name"], pretrained=False, global_pool="avg", img_size=bcfg["img"], **kw)
        if not load_weights:
            return Grader(trunk, trunk.num_features, prior), {"missing_keys": []}
        if str(bcfg["weights"]).endswith(".safetensors"):  # encoder extracted once by extract_retfound_encoder.py (same key filter)
            from safetensors.torch import load_file
            sd = load_file(bcfg["weights"])
        else:
            ck = _load_retfound(bcfg["weights"])
            sd = ck.get("model", ck)
        sd = {k: v for k, v in sd.items() if not (k.startswith("decoder") or k.startswith("head") or k in ("mask_token", "decoder_pos_embed")
                                                  or k.startswith("norm."))}
        res = trunk.load_state_dict(sd, strict=False)
        info = {"missing_keys": res.missing_keys[:20], "unexpected_keys": res.unexpected_keys[:20]}
        if any(k.startswith("blocks.") or k.startswith("patch_embed") or k == "cls_token" for k in res.missing_keys):
            raise RuntimeError(f"RETFound checkpoint does not match the trunk; missing {res.missing_keys[:5]}")
    if grad_ckpt and hasattr(trunk, "set_grad_checkpointing"):
        trunk.set_grad_checkpointing(True)
    return Grader(trunk, trunk.num_features, prior), info


def param_groups(model, bcfg, lr, wd):
    """Layer-wise LR decay for ViTs (bcfg['llrd'] < 1); plain groups otherwise. No weight decay on norms, biases, tokens."""
    llrd = bcfg.get("llrd", 1.0)
    nblocks = len(getattr(model.trunk, "blocks", [])) if llrd < 1 else 0
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("head."):
            scale = bcfg.get("head_lr_mult", 1.0)
        elif nblocks:
            if n.startswith("trunk.blocks."):
                layer = int(n.split(".")[2]) + 1
            elif any(t in n for t in ("patch_embed", "cls_token", "pos_embed", "reg_token")):
                layer = 0
            else:
                layer = nblocks + 1
            scale = llrd ** (nblocks + 1 - layer)
        else:
            scale = 1.0
        no_wd = p.ndim <= 1 or n.endswith(".bias") or "token" in n or "pos_embed" in n
        key = (scale, no_wd)
        groups.setdefault(key, {"params": [], "lr": lr * scale, "weight_decay": 0.0 if no_wd else wd, "lr_scale": scale})
        groups[key]["params"].append(p)
    return list(groups.values())


# ----------------------------------------------------------------------------- outputs and metrics
def coral_loss(logits, y):
    t = (y[:, None] > torch.arange(K - 1, device=y.device)[None, :]).float()
    return F.binary_cross_entropy_with_logits(logits.float(), t, reduction="none").mean(1).mean()  # mean over k (spec s.5)


def coral_probs(logits):
    """Cumulative logits (n,4) -> class probabilities (n,5). Monotone by construction of the head."""
    c = torch.sigmoid(logits.float())
    ones, zeros = torch.ones_like(c[:, :1]), torch.zeros_like(c[:, :1])
    c = torch.cat([ones, c, zeros], 1)
    return (c[:, :-1] - c[:, 1:]).clamp_min(0.0)


def qwk(y, p, k=K):
    y, p = np.asarray(y, int), np.asarray(p, int)
    o = np.zeros((k, k))
    np.add.at(o, (y, p), 1)
    w = np.subtract.outer(np.arange(k), np.arange(k)) ** 2 / (k - 1) ** 2
    e = np.outer(o.sum(1), o.sum(0)) / max(o.sum(), 1)
    den = (w * e).sum()
    return float(1 - (w * o).sum() / den) if den > 0 else float("nan")


def auc(y_bin, s):
    y_bin, s = np.asarray(y_bin, bool), np.asarray(s, float)
    n1, n0 = y_bin.sum(), (~y_bin).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(s).rank().to_numpy()
    return float((r[y_bin].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def prior_logits(y):
    """Cumulative-logit initial biases from training marginals P(grade >= k), k = 1..4."""
    y = np.asarray(y)
    p = np.array([(y >= k).mean() for k in range(1, K)]).clip(1e-3, 1 - 1e-3)
    return list(np.log(p / (1 - p)))


def cosine_lr(step, total, warmup, floor=0.1):
    """Linear warm-up, then cosine from 1 to `floor` (fraction of peak) at the last step."""
    if step < warmup:
        return (step + 1) / warmup
    c = 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
    return floor + (1 - floor) * c
