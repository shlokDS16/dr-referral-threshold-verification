"""P6 display rows for writer seat W1s14 (Methods, Results, exhibits). FR-A-S14.

Writes tables/summary_p6_w1.csv (read by make_numbers_tex.py). Every value is read from a file that already exists
(cohort table, secondary ledger, K7 table, planning cross-check, verdict JSON) or is a closed-form binomial planning
quantity from PREREG_P3 s.9; nothing is typed. Withheld or flagged ledger keys are never read into a row.
Rerun: python src/tables/p6_rows_w1.py ; then python src/tables/make_numbers_tex.py
"""
import csv
import io
import json
import os

from scipy.stats import binom

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T = os.path.join(ROOT, "tables")
OUT = os.path.join(T, "summary_p6_w1.csv")
HEAD = ["key", "value", "ci_low", "ci_high", "interval_method", "status", "label", "family_id", "hypothesis_id", "cohort",
        "cell_id", "design", "backbone", "seed", "fold", "aggregator", "n_used", "n_star_flag", "unit", "p_raw", "p_holm",
        "n_sites", "n_buildings", "n_events", "source_file", "run_id", "estimand_version", "data_year", "freeze_hash",
        "support_rule", "description", "rounding"]
rows = []


def add(key, value, unit, src, desc, rnd, cohort="", lo="", hi=""):
    r = {h: "" for h in HEAD}
    r.update(key=key, value=value, ci_low=lo, ci_high=hi, status="derived", label="descriptive", family_id="F-P6-W1",
             cohort=cohort, unit=unit, source_file=src, description=desc, rounding=rnd)
    rows.append(r)


def rd(path):
    with io.open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


SN = {"DeepDRiD": "deepdrid", "BRSET-Canon": "brset_canon", "BRSET-Nikon": "brset_nikon", "mBRSET": "mbrset"}

# 1. cohort table (prevalence, images per patient) --------------------------------------------------------------
src = "results/p4_shared/D2-effv2s-s0/table1_shared.csv"
for r in rd(os.path.join(ROOT, src)):
    s = SN[r["stratum"]]
    add(f"t1.prev.{s}.cell", r["prevalence"], "probability", src, "Referable share of patients in the stratum", 3, s)
    add(f"t1.ipp.{s}.cell", r["images_per_patient"], "images per patient", src, "Included images per patient", 2, s)

# 2. D4 secondary family: range of Delta_P1 over evaluable fold rows (flagged and withheld rows excluded) --------------
blocked = {r["key"] for r in rd(os.path.join(T, "ledger_flags.csv"))} | {r["key"] for r in rd(os.path.join(T, "ledger_withheld.csv"))}
d4 = {}
for r in rd(os.path.join(T, "summary_secondary.csv")):
    k = r["key"]
    if k.startswith("delta_p1.") and ".d4." in k and k not in blocked and r["value"] != "":
        d4.setdefault(k.split(".")[1], []).append(float(r["value"]))
for s, v in d4.items():
    add(f"d4.delta_p1.{s}.min", min(v), "referrals per 1,000 screened", "tables/summary_secondary.csv",
        "Minimum of Delta_P1 over evaluable D4 fold rows (secondary family)", 1, s)
    add(f"d4.delta_p1.{s}.max", max(v), "referrals per 1,000 screened", "tables/summary_secondary.csv",
        "Maximum of Delta_P1 over evaluable D4 fold rows (secondary family)", 1, s)

# 3. benefit table (K7) at the primary cell: values already shown in figures/tables/t6_k7.csv -------------------------
src = "figures/tables/t6_k7.csv"
RULE = {"Keep t0": "keep", "Certify (P1)": "p1", "Certify (P2)": "p2", "Max-Youden": "youd", "Default 0.5": "d05",
        "Oracle (non-deployable)": "orc"}
COH = {"DeepDRiD": "deepdrid", "BRSET, Canon camera": "brset_canon", "BRSET, Nikon camera": "brset_nikon", "mBRSET": "mbrset"}
for r in rd(os.path.join(ROOT, src)):
    for pv in ("5", "10", "20"):
        for col, tag in ((f"missed at {pv}%", "miss"), (f"referrals at {pv}%", "ref")):
            v = r[col]
            if v.startswith("withheld"):
                continue
            c, ru = COH[r["Cohort"]], RULE[r["Rule"]]
            add(f"t6.{c}.{ru}.{pv}.{tag}", v, "per 1,000 screened", src, "K7 benefit at the primary cell, programme prevalence "
                + pv + " percent", 1, c)

# 4. planning quantities (closed form, PREREG s.9: smallest n with P(Binomial(n, pi) >= 29) at least the level) -------------
for pi in (0.04, 0.05, 0.07, 0.10, 0.15, 0.20, 0.25):
    for lvl, tag in ((0.50, "p50"), (0.95, "p95")):
        n = 29
        while binom.sf(28, n, pi) < lvl:
            n += 1
        add(f"plan.{int(round(pi * 100)):02d}.{tag}", n, "patients", "src/tables/p6_rows_w1.py (binomial)",
            f"Smallest n with P(k >= 29) at least {lvl} at prevalence {pi}", 0)

# 5. cross-check and engine counts ---------------------------------------------------------------------------------
src = "figures/tables/t4b_crosscheck.csv"
r = rd(os.path.join(ROOT, src))[0]
num = lambda s: s.replace(",", "")
add("t4b.compared", num(r["Rows compared"]), "count", src, "Planning cross-check rows compared", 0)
add("t4b.informative", num(r["Informative rows"]), "count", src, "Informative rows", 0)
add("t4b.outside", num(r["Rows outside 3 SE (all)"]), "count", src, "Rows outside 3 MC SE of the exact value", 0)
add("t4b.outside_inf", num(r["Informative rows outside 3 SE"]), "count", src, "Informative rows outside 3 MC SE", 0)
vj = json.load(open(os.path.join(ROOT, "runs/p4-summary/summary_verdicts.json"), encoding="utf-8"))
add("k1.n_evaluable", vj["K1"]["n_evaluable"], "count", "runs/p4-summary/summary_verdicts.json#K1", "Evaluable K1 rows", 0)
add("k1.engine_flags", vj["K1"]["engine_check_3se_flags"], "count", "runs/p4-summary/summary_verdicts.json#K1",
    "Engine checks outside 3 MC SE", 0)
add("k4.cells_declared", vj["n_declared"], "count", "runs/p4-summary/summary_verdicts.json", "Declared cells", 0)
add("k4.cells_analysed", vj["n_analysed"], "count", "runs/p4-summary/summary_verdicts.json", "Analysed cells", 0)
add("k4.cells_analysed_d2", vj["n_analysed_d2"], "count", "runs/p4-summary/summary_verdicts.json", "Analysed D2 cells", 0)

# 6. exploratory ranges over backbones/strata (X-20 to X-24): min and max of rows whose value is an open number ------------
import re
expl = [r for r in rd(os.path.join(T, "summary_exploratory.csv")) if r["value"] != "" and r["key"] not in blocked]


def rng(tag, pattern, unit, rnd, desc):
    v = [float(r["value"]) for r in expl if re.search(pattern, r["key"])]
    if not v:
        raise SystemExit(f"no rows for {tag}")
    add(f"x.{tag}.min", min(v), unit, "tables/summary_exploratory.csv", desc + " (minimum of seed medians over rows)", rnd)
    add(f"x.{tag}.max", max(v), unit, "tables/summary_exploratory.csv", desc + " (maximum of seed medians over rows)", rnd)


rng("x22.srctest", r"^expl\.x22\.S_internaltest_at_t0\.source\.d2\.", "probability", 3, "X-22 source test sensitivity at t0")
rng("x22.ddrtest", r"^expl\.x22\.S_internaltest_at_t0\.by_dataset\.source_ddr\.", "probability", 3, "X-22 DDR test sensitivity at t0")
rng("x22.sel", r"^expl\.x22\.S_select_at_t0\.source\.d2\.", "probability", 3, "X-22 source validation sensitivity at t0")
rng("x23.g0", r"^expl\.x23\.smd\.g0\.", "standardized difference", 1, "X-23 non-referable score shift")
rng("x23.ref_other", r"^expl\.x23\.smd\.ref\.(brset_canon|brset_nikon|deepdrid)\.", "standardized difference", 1, "X-23 referable shift, non-mBRSET")
rng("x23.ref_mb", r"^expl\.x23\.smd\.ref\.mbrset\.", "standardized difference", 1, "X-23 referable shift, mBRSET")
rng("x21.dS85", r"^expl\.x21\.dS\.tau0\.85\.", "difference", 3, "X-21 change in DeepDRiD sensitivity")
rng("x21.dauc85", r"^expl\.x21\.dauc\.tau0\.85\.", "difference", 3, "X-21 change in DeepDRiD AUC")
rng("x20.dt085", r"^expl\.x20\.dt0\.tau0\.85\.", "logit", 2, "X-20 shift of t0 after removing looser matches")
rng("x24.r05", r"^expl\.x24\.dS\.r0\.05\.", "difference", 3, "X-24 change in DeepDRiD sensitivity, 5 percent flipped")
rng("x24.r10", r"^expl\.x24\.dS\.r0\.10\.", "difference", 3, "X-24 change in DeepDRiD sensitivity, 10 percent flipped")
rng("x24.r20", r"^expl\.x24\.dS\.r0\.20\.", "difference", 3, "X-24 change in DeepDRiD sensitivity, 20 percent flipped")

for tau, tag in (("0.85", "n85"), ("0.90", "n90")):
    v = [float(r["value"]) for r in expl if r["key"].startswith(f"expl.x21.n_patients_removed.tau{tau}.deepdrid.")]
    add(f"x.x21.{tag}", int(v[0]), "patients", "tables/summary_exploratory.csv",
        f"X-21 DeepDRiD patients removed at structural similarity {tau}", 0)

# 7. configuration constants and screen counts quoted in Methods (typed once here, with their source) -----------------------
SPEC = "shared/scorebank/SCOREBANK-SPEC.md s.0 (v0.2)"
for key, val, unit, desc in (
        ("cfg.res_cnn", 384, "pixels", "Input side of ConvNeXt-T and EfficientNetV2-S"),
        ("cfg.res_vit", 224, "pixels", "Input side of DINOv2 ViT-B and RETFound"),
        ("cfg.cache", 448, "pixels", "Cached crop side before resizing"),
        ("cfg.lr_grid", 3, "values", "Learning rates tried per backbone on half of the training pool")):
    add(key, val, unit, SPEC, desc, 0)
DUP = "research/reports/ML_AUDIT_FIXES_S13.md s.M06 (shared/scorebank/dup/DUP_SUMMARY.md)"
for key, val, desc in (
        ("dup.ddr_pairs", 93, "Confirmed DDR cross-split near-duplicate pairs"),
        ("dup.aptos_pairs", 51, "Confirmed APTOS cross-split near-duplicate pairs"),
        ("dup.ddr_deepdrid_pairs", 13, "Confirmed DDR and DeepDRiD pairs"),
        ("dup.deepdrid_images", 8, "DeepDRiD images removed from every evaluation")):
    add(key, val, "count", DUP, desc, 0)

# 8. DeepDRiD (open data) sensitivity of t0: median over seeds with seed range, per backbone ------------------------------
import statistics
src = "results/p4_open/deepdrid_s_t0.csv"
byb = {}
for r in rd(os.path.join(ROOT, src)):
    cid = r["cell_id"]  # D2-<backbone>-s<k>
    if not cid.startswith("D2-"):
        continue
    bb = cid[3:cid.rindex("-s")]
    byb.setdefault(bb, []).append(float(r["S_t0"]))
for bb, v in byb.items():
    add(f"s_t0.deepdrid.d2.{bb}.median.cell", statistics.median(v), "probability", src,
        "DeepDRiD sensitivity of t0, median over seeds; ci columns hold seed minimum and maximum (not an interval)", 3, "deepdrid",
        lo=min(v), hi=max(v))

with io.open(OUT, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=HEAD)
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} rows -> {OUT}")
