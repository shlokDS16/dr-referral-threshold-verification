"""FR-A-S21 controller's independent check (own code, no import from the s21 scripts or make_t0) of
X-25 (DeepDRiD primary cell, open data) and X-28 (open data). Prints pass/fail against tables/summary_s21.csv."""
import csv
from pathlib import Path
import numpy as np
import pandas as pd
A = Path(__file__).resolve().parents[2]
B = A.parent / "shared" / "scorebank" / "scores"
led = {r["key"]: r["value"] for r in csv.DictReader(open(A / "tables" / "summary_s21.csv", encoding="utf-8"))}


def thr(x):  # the (floor(K/10)+1)-th smallest referable score
    return np.sort(np.asarray(x, float))[len(x) // 10]


def graded(d):
    return d[d["icdr_grade"].notna() & ~d["train_excluded"].astype(bool)]


ok = True
d = pd.read_parquet(B / "effv2s__pooled_public.parquet")
d = d[d["run_id"] == "effv2s__pooled_public__s0"]
src = graded(d[d["dataset"].isin(["ddr", "aptos2019", "idrid"]) & (d["split_role"] == "internal_test")])
tgt = graded(d[d["dataset"] == "deepdrid"]).groupby("patient_id").agg(s=("logit_k2", "max"), g=("icdr_grade", "max"))
want_q, want_s = float(led["expl.s21.x25.q_t0cal.deepdrid.primary"]), float(led["expl.s21.x25.s_t0cal.deepdrid.primary"])
for name, s in (("graded", src), ("graded+gradable", src[src["gradable"].astype(bool)])):
    t = thr(s.loc[s["icdr_grade"] >= 2, "logit_k2"])
    q, se = 1000 * (tgt["s"] >= t).mean(), (tgt.loc[tgt["g"] >= 2, "s"] >= t).mean()
    print("X-25", name, "q=%.1f (ledger %.1f) sens=%.3f (ledger %.3f)" % (q, want_q, se, want_s), len(tgt))
res = {}
for f in sorted(B.glob("*__deepdrid_src.parquet")):
    bb = f.name.split("__")[0]
    e = pd.read_parquet(f)
    e = e[(e["dataset"] == "deepdrid") & e["split_role"].isin(["select", "internal_test"])]
    for rid, g in e.groupby("run_id"):
        g = graded(g)
        g = g[g["gradable"].astype(bool)]
        c, v = g[g["split_role"] == "select"], g[g["split_role"] == "internal_test"]
        cp = c.groupby("patient_id").agg(s=("logit_k2", "max"), g=("icdr_grade", "max"))
        vp = v.groupby("patient_id").agg(s=("logit_k2", "max"), g=("icdr_grade", "max"))
        ti, tp = thr(c.loc[c["icdr_grade"] >= 2, "logit_k2"]), thr(cp.loc[cp["g"] >= 2, "s"])
        pos = vp[vp["g"] >= 2]["s"]
        res.setdefault(bb, []).append(((pos >= tp).mean() - (pos >= ti).mean(), 1000 * ((vp["s"] >= tp).mean() - (vp["s"] >= ti).mean())))
for bb, r in sorted(res.items()):
    ds, dq = np.median([a for a, _ in r]), np.median([b for _, b in r])
    a, b = float(led["expl.s21.x28.ds." + bb]), float(led["expl.s21.x28.dq." + bb])
    good = abs(ds - a) < 0.0006 and abs(dq - b) < 0.6
    ok &= good
    print("X-28", bb, "ds=%.4f (%.4f) dq=%.1f (%.1f)" % (ds, a, dq, b), "PASS" if good else "FAIL")
allr = [x for r in res.values() for x in r]
print("runs", len(allr), "ds<0", sum(a < 0 for a, _ in allr), "ds=0", sum(a == 0 for a, _ in allr), "dq<0", sum(b < 0 for _, b in allr), "X-28", "PASS" if ok else "FAIL")

# disclosure identities: the credentialed L1 rows must be functions of values already published
pub = {}
for f in (A / "tables").glob("*.csv"):
    if f.name != "summary_s21.csv":
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r.get("key") and r.get("value"):
                pub[r["key"]] = r["value"]
PC = "d2.effv2s.d2-effv2s-s0"
for s in ("brset_canon", "brset_nikon", "mbrset"):
    q0, q1 = pub.get(f"q_t0.{s}.{PC}.cell"), led.get(f"expl.s21.q_p1.{s}")
    dp = pub.get(f"delta_p1.{s}.{PC}.nstar")
    pc = pub.get(f"p_cert.{s}.{PC}.nstar") or pub.get(f"p_cert_p1.{s}.{PC}.nstar")
    pdcl, du = led.get(f"expl.s21.p_decline.{s}"), led.get(f"expl.s21.delta_uncond.{s}")
    i1 = None if None in (q0, q1, dp) else abs(float(q0) + float(dp) - float(q1)) <= 1.5
    i2 = None if None in (pc, pdcl) else abs(1 - float(pc) - float(pdcl)) <= 0.0015
    i3 = None if None in (pc, du, dp) else abs(float(pc) * float(dp) - float(du)) <= 2.0
    print("disclosure", s, "q_p1=q_t0+delta:", i1, "p_decline=1-p_cert:", i2, "uncond=p_cert*delta:", i3, "p_cert published:", pc is not None)
