"""T4: planning PROJECTION (binomial at stated planning prevalences) plus the exact cross-check summary. Reads tables/planning_crosscheck.csv only."""
from tabhelp import *
p = pd.read_csv(TAB / "planning_crosscheck.csv")
proj = p.groupby(["planning_prevalence", "n_used"]).binomial_projection.first().reset_index()
H = ["Planning prevalence", "Graded patients for P(certificate) >= 0.80", "... >= 0.90", "... >= 0.95"]
rows = []
for pv, g in proj.groupby("planning_prevalence"):
    g = g.sort_values("n_used"); r = [f"{pv:.2f}"]
    for tgt in (0.80, 0.90, 0.95):
        h = g[g.binomial_projection >= tgt]
        r.append(str(int(h.n_used.iloc[0])) if len(h) else f"not reached (grid ends at {int(g.n_used.max())})")
    rows.append(r)
write_table("t4_planning", H, rows, align="rrrr",
            note="PROJECTION: binomial P(k >= 29), smallest n on the file's grid (the grid of planning_crosscheck.csv, n_used values) at which the projection reaches the target; not a validation.")
# exact cross-check summary (second table)
n_all = len(p); n_inf = int(p.informative.sum()); n_out = int((~p.within_3se_exact).sum()); n_inf_out = int((~p.within_3se_exact & p.informative).sum())
H2 = ["Rows compared", "Informative rows", "Rows outside 3 SE (all)", "Informative rows outside 3 SE", "Replicates per row (M, min-max)"]
rows2 = [[f"{n_all:,}", f"{n_inf:,}", str(n_out), str(n_inf_out), f"{int(p.replicate_M.min()):,} to {int(p.replicate_M.max()):,}"]]
write_table("t4b_crosscheck", H2, rows2, align="rrrrr",
            note="Replicate p_cert against the exact hypergeometric P(X >= 29) at each cohort's own prevalence (D-S09-3).")
