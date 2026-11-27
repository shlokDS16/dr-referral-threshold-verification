"""FR score bank: train one frozen DR grader (backbone x design x seed [x fold]), resumable in chunks. SCOREBANK-SPEC s.5-7, 11.

Run (normally through src/run_queue.py, which wraps every chunk in gpu_guard.py):
  python "<PROJECT_ROOT>/shared/scorebank/src/train_grader.py" --backbone convnext_tiny --design pooled_public --seed 0
  D4:        ... --design brset_src_cv --seed 0 --fold 2
  LR check:  ... --design pooled_public --seed 0 --lr-check 2e-4   (half pool, lrcheck epochs, no scoring file kept)
Options: --max-minutes M (self-limit: saves state and exits 3 after M minutes), --smoke (few steps, runs/_smoke/).
Exit codes: 0 done (done.json), 3 chunk ended (run again to resume), other = error.
Selection, early stopping and the LR check use `select` images only (source side). No target image is used for any choice.
Learning rate: --lr-check value, else runs/lr_choice.json[backbone] (written by run_queue.py from the LR check), else error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sb_common as C  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, rows, size, bs, device, workers):
    model.eval()
    dl = torch.utils.data.DataLoader(C.CacheDS(rows, size, train=False), batch_size=bs, shuffle=False, num_workers=min(2, workers),
                                     pin_memory=True)  # 2 eval workers: RAM (red-team M8)
    zs, ls, ys = [], [], []
    for x, y, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, lg = model(C.prep(x, device))
        zs.append(z.float().cpu()), ls.append(lg.float().cpu()), ys.append(y)
    z, lg, y = torch.cat(zs), torch.cat(ls), torch.cat(ys)
    yn, zn = y.numpy(), z.numpy()
    pred = (lg > 0).sum(1).numpy()
    out = dict(m_sel=C.m_sel(zn, yn, rows.dataset.to_numpy()), val_loss=float(C.coral_loss(lg, y)),
               val_auc_k2=C.auc(yn >= 2, zn), val_qwk=C.qwk(yn, pred))
    for k in range(1, 5):
        out[f"val_auc_k{k}"] = C.auc(yn >= k, zn)
    return out


def git_commit():
    import subprocess
    r = subprocess.run(["git", "-C", str(C.SB), "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(C.SB), "status", "--porcelain", "--", "src", "scorebank_config.json"], capture_output=True, text=True)
    return r.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")


def weights_sha(path):
    """sha256 of the pretrained weights, from the npj weights manifest (re-checked once at the smoke test)."""
    man = json.loads(Path("<HOME>/Downloads/NRDI review paper/data/weights/weights_manifest.json").read_text(encoding="utf-8"))
    if str(path).endswith("retfound_encoder.safetensors"):
        return json.loads((Path(path).parent / "retfound_encoder.json").read_text(encoding="utf-8"))["out_sha256"]
    name = Path(path).name if Path(path).suffix == ".pth" else Path(path).parent.name
    for r in man:
        if name in r["path"]:
            return r["sha256"]
    return None


def half_pool(tr):
    """LR-check pool: fixed seeded half of the training rows, stratified by dataset and grade (seed 0)."""
    return tr.groupby(["dataset", "icdr_grade"], group_keys=False).apply(lambda g: g.sample(frac=0.5, random_state=0)).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--design", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--lr-check", type=float, default=None)
    ap.add_argument("--max-minutes", type=float, default=1e9)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = C.load_cfg()
    bcfg = dict(cfg["backbones"][a.backbone])
    dcfg = cfg["designs"][a.design]
    tcfg = {**cfg["train"], **dcfg.get("train_overrides", {})}
    if a.lr_check is not None:
        run_id = f"{a.backbone}__lrcheck__lr{a.lr_check:g}"
    else:
        run_id = f"{a.backbone}__{a.design}__s{a.seed}" + (f"f{a.fold}" if a.fold is not None else "")
    run_dir = C.SB / "runs" / ("_smoke" if a.smoke else "") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "done.json").exists():
        print("already done", run_id)
        return 0
    if a.lr_check is not None:
        lr = a.lr_check
    else:
        lc = C.SB / "runs" / "lr_choice.json"
        choice = json.loads(lc.read_text(encoding="utf-8")) if lc.exists() else {}
        if a.backbone not in choice and not a.smoke:
            raise RuntimeError(f"no LR chosen for {a.backbone}: run the LR check first")
        lr = choice.get(a.backbone, bcfg["lr_grid"][1])
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(float(tcfg["mem_frac"]))
    device = torch.device("cuda")

    d = C.load_index()
    roles = C.assign_roles(d, dcfg, a.fold)
    tr, se = C.train_rows(d, roles, "train"), C.train_rows(d, roles, "select")
    epochs = tcfg["epochs"]
    if a.lr_check is not None:
        tr, epochs = half_pool(tr), tcfg["lrcheck_epochs"]
    if a.smoke:
        tr = tr.sample(min(64, len(tr)), random_state=0).reset_index(drop=True)
        se = se.groupby("dataset", group_keys=False).apply(lambda g: g.sample(min(24, len(g)), random_state=0)).reset_index(drop=True)
    size, micro, workers = bcfg["img"], bcfg["micro_batch"], tcfg["workers"]
    accum = max(1, tcfg["eff_batch"] // micro)
    per_epoch = dcfg.get("samples_per_epoch") or len(tr)
    micro_per_epoch = math.ceil(per_epoch / micro)
    opt_per_epoch = math.ceil(micro_per_epoch / accum)
    if a.smoke:
        epochs, micro_per_epoch, opt_per_epoch = 1, 4 * accum, 4
    total_micro = epochs * micro_per_epoch
    total_opt = epochs * opt_per_epoch
    warm = max(1, int(tcfg["warmup_frac"] * total_opt))
    min_ep = tcfg.get("min_epochs", 0)

    model, info = C.build_grader(bcfg, C.prior_logits(tr.icdr_grade), grad_ckpt=bcfg.get("grad_ckpt", False))
    model.to(device)
    if bcfg.get("channels_last"):
        model = model.to(memory_format=torch.channels_last)
    from timm.utils import ModelEmaV3
    ema = ModelEmaV3(model, decay=tcfg["ema_decay"], use_warmup=True)
    opt = torch.optim.AdamW(C.param_groups(model, bcfg, lr, tcfg["weight_decay"]), lr=lr, betas=(0.9, 0.999))
    state = dict(micro=0, opt_step=0, best=None, best_aux=None, best_epoch=None, bad_evals=0, hist=[], loss_sum=0.0, loss_n=0)
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)  # our own file: tensors, dicts, numbers only
        model.load_state_dict(ck["model"])
        ema.module.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        torch.manual_seed(a.seed * 7919 + state["micro"])  # fresh stochastic-depth stream after a resume (red-team M7)
        print(f"resumed {run_id} at micro-step {state['micro']}/{total_micro}", flush=True)

    if "samples_per_epoch" in dcfg:
        sampler = C.WeightedStepSampler(tr.icdr_grade.astype(int).to_numpy(), micro, a.seed, total_micro, per_epoch, start_step=state["micro"])
        p = sampler.effective_prior()
        yv = tr.icdr_grade.astype(int).to_numpy()
        pi_eff = [float(p[yv >= k].sum()) for k in range(1, 5)]
    else:
        sampler = C.StepBatchSampler(len(tr), micro, a.seed, total_micro, start_step=state["micro"])
        pi_eff = [float((tr.icdr_grade >= k).mean()) for k in range(1, 5)]
    pi_src = [float((tr.icdr_grade >= k).mean()) for k in range(1, 5)]
    meta = dict(run_id=run_id, backbone=a.backbone, design=a.design, seed=a.seed, fold=a.fold, lr_check=a.lr_check, lr=lr,
                n_train=len(tr), n_select=len(se), select_sets={k: int(v) for k, v in se.dataset.value_counts().items()},
                img=size, micro_batch=micro, accum=accum, eff_batch=micro * accum, epochs=epochs, samples_per_epoch=per_epoch,
                total_opt_steps=total_opt, warmup_steps=warm, cfg_md5=hashlib.md5(C.CFG_PATH.read_bytes()).hexdigest(),
                weights=bcfg["weights"], load_info=info, smoke=a.smoke, pi_src=pi_src, pi_eff=pi_eff,
                train_grade_counts={str(k): int(v) for k, v in tr.icdr_grade.value_counts().sort_index().items()},
                torch=torch.__version__, python=sys.version.split()[0], git_commit=git_commit(), weights_sha256=weights_sha(bcfg["weights"]))
    import timm
    meta["timm"] = timm.__version__
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")

    ds = C.CacheDS(tr, size, train=True, seed=a.seed, strength=tcfg["aug_strength"])
    dl = torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=workers, pin_memory=True,
                                     prefetch_factor=4 if workers else None)
    t0 = t_ck = time.time()
    model.train()
    eb = bcfg.get("eval_batch", micro * 2)

    def save_last():
        atomic_save(dict(model=model.state_dict(), ema=ema.module.state_dict(), opt=opt.state_dict(), state=state), last)

    opt.zero_grad(set_to_none=True)
    stop = False
    for x, y, _ in dl:
        x = C.prep(x, device)
        if bcfg.get("channels_last"):
            x = x.contiguous(memory_format=torch.channels_last)
        y = y.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, lg = model(x)
        loss = C.coral_loss(lg, y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at micro-step {state['micro']}")
        (loss / accum).backward()
        state["micro"] += 1
        state["loss_sum"] += float(loss)
        state["loss_n"] += 1
        if state["micro"] % accum == 0 or state["micro"] % micro_per_epoch == 0:
            f = C.cosine_lr(state["opt_step"], total_opt, warm, tcfg["lr_floor"])
            for g in opt.param_groups:
                g["lr"] = lr * g["lr_scale"] * f
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            state["opt_step"] += 1
            ema.update(model, step=state["opt_step"])
        if state["micro"] % micro_per_epoch == 0:
            ep = state["micro"] // micro_per_epoch
            m = evaluate(ema.module, se, size, eb, device, workers)
            m.update(epoch=ep, opt_step=state["opt_step"], train_loss=state["loss_sum"] / max(1, state["loss_n"]), lr=opt.param_groups[0]["lr"],
                     minutes=round((time.time() - t0) / 60, 2), max_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            state["loss_sum"], state["loss_n"] = 0.0, 0
            better = state["best"] is None or m["m_sel"] > state["best"] or (m["m_sel"] == state["best"] and m["val_loss"] < state["best_aux"])
            if better:
                state.update(best=m["m_sel"], best_aux=m["val_loss"], best_epoch=ep)
                if a.lr_check is None:
                    sd = {k: (t.half() if (t.is_floating_point() and not k.startswith("head.")) else t).contiguous()
                          for k, t in ema.module.state_dict().items()}
                    save_file(sd, str(run_dir / "best.safetensors.tmp"))
                    os.replace(run_dir / "best.safetensors.tmp", run_dir / "best.safetensors")
            elif ep > min_ep:
                state["bad_evals"] += 1
            m["is_best"] = int(better)
            state["hist"].append(m)
            pd.DataFrame(state["hist"]).to_csv(run_dir / "metrics.csv", index=False)
            print(f"[{run_id}] ep {ep}/{epochs} train {m['train_loss']:.4f} m_sel {m['m_sel']:.4f} val_loss {m['val_loss']:.4f} "
                  f"auc_k2 {m['val_auc_k2']:.4f} best@{state['best_epoch']} mem {m['max_mem_gb']}GB {m['minutes']}min", flush=True)
            save_last()
            t_ck = time.time()
            if a.lr_check is None and not a.smoke and state["bad_evals"] >= tcfg["patience_epochs"]:
                print("early stop", flush=True)
                stop = True
        elif time.time() - t_ck > tcfg["ckpt_minutes"] * 60:
            save_last()
            t_ck = time.time()
        if stop:
            break
        if (time.time() - t0) / 60 > a.max_minutes and state["micro"] < total_micro:
            save_last()
            print(f"chunk end at micro-step {state['micro']}", flush=True)
            return 3
    done = dict(run_id=run_id, best_epoch=state["best_epoch"], best_m_sel=state["best"], best_val_loss=state["best_aux"], epochs_run=state["micro"] / micro_per_epoch,
                lr=lr, finished=time.strftime("%Y-%m-%d %H:%M:%S"), peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    if a.lr_check is None:
        done["best_sha256"] = sha256(run_dir / "best.safetensors")
    (run_dir / "done.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
    if last.exists():
        last.unlink()  # keep only the best (EMA, fp16) checkpoint per run (disk)
    print("done", json.dumps(done), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
