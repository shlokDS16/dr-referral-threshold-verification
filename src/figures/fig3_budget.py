"""Fig 3: planning PROJECTION of P(certificate) vs graded patients, with the exact hypergeometric cross-check (primary cell)."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from style import *
apply_style(); L = Ledger()
pc = pd.read_csv(TAB / "planning_crosscheck.csv")
pc = pc[pc.cell_id == PRIMARY_CELL]
allr = load_all()
fig, axs = plt.subplots(2, 2, figsize=(W2, 5.4), constrained_layout=True)
for j, (ax, st) in enumerate(zip(axs.flat, STRATA)):
    nm = [k for k, v in SNAME.items() if v == st][0]
    r = pc[pc.stratum == nm].sort_values("n_used")
    nstar = int(L.v(f"delta_p1.{st}.d2.effv2s.{PRIMARY_CELL.lower()}.nstar", "n_used"))
    prev, plan = r.cohort_prevalence.iloc[0], r.planning_prevalence.iloc[0]
    n = r.n_used.values
    ax.plot(n, r.binomial_projection, color=OI["orange"], ls="--", lw=1.6, label="projection: binomial at planning prevalence", zorder=2)
    ax.plot(n, r.exact_hypergeom_pcert, color=INK, lw=1.2, label="exact hypergeometric at cohort prevalence", zorder=3)
    se = np.sqrt(np.clip(r.replicate_pcert * (1 - r.replicate_pcert), 0, None) / r.replicate_M)
    ax.errorbar(n, r.replicate_pcert, yerr=3 * se, fmt="o", ms=4, color=OI["vermillion"], ecolor=OI["vermillion"], elinewidth=0.8, capsize=0,
                label="engine replicates (error bars: 3 MC SE)", zorder=4)
    ax.axvline(nstar, color=INK2, lw=0.8, ls=":")
    ax.text(nstar, 0.30, f"n* = {nstar}", rotation=90, ha="right", va="center", fontsize=SZ["tick"], color=INK2, bbox=dict(fc="white", ec="none", pad=0.5))
    ax.set_ylim(-0.03, 1.04); ax.set_xlim(0, n.max() * 1.03)
    ax.set_title(f"{SLAB[st]}\n(cohort prevalence {prev:.3f}; planning prevalence {plan:.2f})", fontsize=SZ["tick"], pad=6)
    panel_letter(ax, "ABCD"[j], dx=-0.14)
    ax.set_xlabel("Graded patients n") if j >= 2 else None
    ax.set_ylabel("P(certificate)") if j % 2 == 0 else None
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=1)
fig.suptitle("Planning projection of P(certificate): a projection, not a validation; exact cross-check at each cohort's own prevalence",
             fontsize=SZ["tick"], x=0.5)
finish(fig, "fig3_budget", L, [f"tables/planning_crosscheck.csv cell {PRIMARY_CELL} ({len(pc)} rows)"])
