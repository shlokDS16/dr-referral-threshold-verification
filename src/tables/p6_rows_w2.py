"""P6 display rows for seat W2s14 (FR-A-S14): derived ONLY from tables/summary*.csv by script.

Writes tables/summary_p6_w2.csv (keys prefixed p6w2., all exploratory or derived display values quoted in the Discussion).
Every row names its source rows in `support_rule`. Credentialed strata are never touched except through the
shown prevalence (patients with a referable grade over patients; both totals are above 10).
Usage: python src/tables/p6_rows_w2.py
"""
import csv, io, os, glob

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T = os.path.join(ROOT, "tables")
OUT = os.path.join(T, "summary_p6_w2.csv")
SRC = ["summary.csv", "summary_secondary.csv", "summary_derived.csv", "summary_exploratory.csv"]
BB = ["convnext_tiny", "dinov2_vitb14", "effv2s", "retfound"]
COLS = None
rows = {}
for f in SRC:
    with io.open(os.path.join(T, f), encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        COLS = rd.fieldnames
        for r in rd:
            rows[r["key"]] = r
withheld = set()
with io.open(os.path.join(T, "ledger_withheld.csv"), encoding="utf-8", newline="") as fh:
    withheld = {r["key"] for r in csv.DictReader(fh)}


def val(k):
    assert k not in withheld, k
    return float(rows[k]["value"])


out = []


def add(key, value, rounding, unit, desc, src_keys, label="exploratory", family="F-P6-W2"):
    r = {c: "" for c in COLS}
    r.update(key=key, value=repr(value), status=label, label=label, family_id=family, unit=unit, rounding=str(rounding),
             source_file="src/tables/p6_rows_w2.py", run_id="p6_w2s14_display", description=desc,
             support_rule="derived from ledger rows: " + ";".join(src_keys))
    out.append(r)


# X-22: source test sensitivity at the frozen threshold, across the four backbones (seed medians)
ks = [f"expl.x22.S_internaltest_at_t0.source.d2.{b}" for b in BB]
add("p6w2.x22.s_test.min", min(val(k) for k in ks), 2, "probability", "Lowest backbone seed-median sensitivity at t0 on the untouched source test split (X-22, exploratory)", ks)
add("p6w2.x22.s_test.max", max(val(k) for k in ks), 2, "probability", "Highest backbone seed-median sensitivity at t0 on the untouched source test split (X-22, exploratory)", ks)
ks = [f"expl.x22.S_internaltest_at_t0.by_dataset.source_ddr.d2.{b}" for b in BB]
add("p6w2.x22.s_test_ddr.min", min(val(k) for k in ks), 2, "probability", "Lowest backbone seed-median sensitivity at t0 on DDR test images (X-22, exploratory)", ks)
add("p6w2.x22.s_test_ddr.max", max(val(k) for k in ks), 2, "probability", "Highest backbone seed-median sensitivity at t0 on DDR test images (X-22, exploratory)", ks)
ks = [f"expl.x22.S_select_at_t0.source.d2.{b}" for b in BB]
add("p6w2.x22.s_select.min", min(val(k) for k in ks), 2, "probability", "Lowest backbone sensitivity at t0 on the validation split that set it (X-22, exploratory)", ks)
# X-24: boundary noise, 10 percent flip probability, DeepDRiD
ks = [f"expl.x24.dS.r0.10.deepdrid.d2.{b}" for b in BB]
add("p6w2.x24.r10.absmin", min(abs(val(k)) for k in ks), 3, "difference", "Smallest backbone fall in DeepDRiD sensitivity at t0 when 10 percent of grade 1 and 2 images cross the referral boundary (X-24, exploratory)", ks)
add("p6w2.x24.r10.absmax", max(abs(val(k)) for k in ks), 3, "difference", "Largest backbone fall in DeepDRiD sensitivity at t0 when 10 percent of grade 1 and 2 images cross the referral boundary (X-24, exploratory)", ks)
# X-21: looser overlap tier (SSIM 0.85), DeepDRiD, largest absolute seed-median change over backbones
ks = [f"expl.x21.dS.tau0.85.deepdrid.d2.{b}" for b in BB]
add("p6w2.x21.ds_absmax", max(abs(val(k)) for k in ks), 3, "difference", "Largest absolute backbone change of DeepDRiD sensitivity at t0 after removing looser-match patients (SSIM 0.85, X-21, exploratory)", ks)
ks = [f"expl.x21.dauc.tau0.85.deepdrid.d2.{b}" for b in BB]
add("p6w2.x21.dauc_absmax", max(abs(val(k)) for k in ks), 3, "difference", "Largest absolute backbone change of DeepDRiD AUC after removing looser-match patients (SSIM 0.85, X-21, exploratory)", ks)
# referable prevalence of each stratum at the primary cell (percent of patients)
for s in ["brset_canon", "brset_nikon", "deepdrid", "mbrset"]:
    kr = f"k_ref.{s}.d2.effv2s.d2-effv2s-s0.cell"
    kn = f"n_pat.{s}.d2.effv2s.d2-effv2s-s0.cell"
    add(f"p6w2.prev.{s}", 100.0 * val(kr) / val(kn), 1, "percent of patients", "Referable patients (grade 2 or worse) as a share of the patients in the stratum, primary cell", [kr, kn], label="derived", family="F-P6-W2")

# literature numbers (claims rows): each value was read in the cited source in FR-A-S14 / FR-A-S13 and is typed here, once, with its locator
LIT = [
    ("p6w2.lit.fda_sens_goal", 0.85, "FDA De Novo summary DEN180001 (IDx-DR), p. 5-6: performance threshold for sensitivity, participant level, more-than-mild DR (read raw PDF text 2026-11-26)"),
    ("p6w2.lit.ipp_null_sens", 0.80, "Ipp et al. 2021 JAMA Netw Open, Methods, Statistical Analysis: null hypothesis sensitivity at most 80 percent, per eye (Europe PMC PMC8593763 full text, 2026-11-26)"),
    ("p6w2.lit.ipp_alt_sens", 0.90, "Ipp et al. 2021 JAMA Netw Open, Methods, Statistical Analysis: alternative hypothesis sensitivity 90.0 percent, per eye (Europe PMC PMC8593763 full text, 2026-11-26)"),
]
for key, v, loc in LIT:
    r = {c: "" for c in COLS}
    r.update(key=key, value=repr(v), status="literature", label="literature", family_id="F-P6-W2", unit="probability", rounding="2",
             source_file="literature", run_id="p6_w2s14_lit", description="Literature value, not a result of this study", support_rule=loc)
    out.append(r)
with io.open(OUT, "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n")
    w.writeheader()
    w.writerows(out)
print(len(out), "rows ->", OUT)
