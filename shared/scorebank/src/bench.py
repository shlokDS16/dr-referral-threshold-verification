"""FR score bank smoke benchmark (SCOREBANK-SPEC s.9 check 5): measured GPU training and inference throughput and peak VRAM
per backbone (synthetic tensors, real model, real optimiser and head), plus data-loader throughput with augmentation.
Run: python "<PROJECT_ROOT>/shared/scorebank/src/bench.py" [--backbones convnext_tiny,...] [--loader]
Writes runs/_smoke/bench.json (appends per backbone). A few minutes of GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sb_common as C  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def bench_backbone(bb, cfg, steps=20):
    bcfg = cfg["backbones"][bb]
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    model, info = C.build_grader(bcfg, [1.0, 0.0, -1.0, -2.0], grad_ckpt=bcfg.get("grad_ckpt", False))
    model.to(dev).train()
    if bcfg.get("channels_last"):
        model = model.to(memory_format=torch.channels_last)
    from timm.utils import ModelEmaV3
    ema = ModelEmaV3(model, decay=0.999, use_warmup=True)
    opt = torch.optim.AdamW(C.param_groups(model, bcfg, 1e-4, 0.05), lr=1e-4)
    mb, s = bcfg["micro_batch"], bcfg["img"]
    x = torch.randint(0, 255, (mb, 3, s, s), dtype=torch.uint8)
    y = torch.randint(0, 5, (mb,), device=dev)
    for i in range(steps + 3):
        if i == 3:
            torch.cuda.synchronize()
            t0 = time.time()
        xx = C.prep(x, dev)
        if bcfg.get("channels_last"):
            xx = xx.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, lg = model(xx)
        loss = C.coral_loss(lg, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        ema.update(model, step=i + 1)
    torch.cuda.synchronize()
    tr_ips = steps * mb / (time.time() - t0)
    peak_train = torch.cuda.max_memory_allocated() / 2**30
    model.eval()
    eb = bcfg.get("eval_batch", 64)
    xe = torch.randint(0, 255, (eb, 3, s, s), dtype=torch.uint8)
    with torch.no_grad():
        for i in range(8):
            if i == 2:
                torch.cuda.synchronize()
                t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, _ = model(C.prep(xe, dev))
        torch.cuda.synchronize()
    inf_ips = 6 * eb / (time.time() - t0)
    res = dict(backbone=bb, img=s, micro_batch=mb, train_img_s=round(tr_ips, 1), infer_img_s=round(inf_ips, 1),
               peak_vram_train_gb=round(peak_train, 2), feat_dim=model.trunk.num_features, load_info=info, z_dtype=str(z.dtype))
    del model, ema, opt
    torch.cuda.empty_cache()
    return res


def bench_loader(cfg, n=640):
    d = C.load_index()
    rows = d[(d.dataset == "ddr") & (d.ok == "1") & d.icdr_grade.notna()].head(n).reset_index(drop=True)
    ds = C.CacheDS(rows, 384, train=True, seed=0, strength=cfg["train"]["aug_strength"])
    out = {}
    for w in (2, 4):
        dl = torch.utils.data.DataLoader(ds, batch_sampler=C.StepBatchSampler(len(rows), 16, 0, n // 16), num_workers=w)
        t0 = time.time()
        for _ in dl:
            pass
        out[f"loader_img_s_w{w}"] = round(n / (time.time() - t0), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", default="convnext_tiny,effv2s,dinov2_vitb14,retfound")
    ap.add_argument("--loader", action="store_true")
    a = ap.parse_args()
    cfg = C.load_cfg()
    out_f = C.SB / "runs" / "_smoke" / "bench.json"
    out_f.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() else {}
    if a.loader:
        res["loader"] = bench_loader(cfg)
        print(res["loader"], flush=True)
    for bb in a.backbones.split(","):
        if not bb:
            continue
        r = bench_backbone(bb, cfg)
        res[bb] = r
        print(json.dumps(r, default=str), flush=True)
        out_f.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
