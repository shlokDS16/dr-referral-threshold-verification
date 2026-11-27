"""Fig 7: K7 deployment units per 1,000 screened at programme prevalences 5, 10, 20 % (primary cell D2-effv2s-s0): missed referable (top row) and referrals (bottom row), one dot per rule and stratum."""
import numpy as np
import matplotlib.pyplot as plt
from style import *
import pandas as pd
apply_style(); L = Ledger()
k = pd.read_csv(TAB / "k7_benefit.csv", dtype=str); k = k[k.cell_id == PRIMARY_CELL]
assert not k.flag.fillna("").str.contains("not_evaluable").any()
RULES = [("t0", "Keep t0", dict(color=OI["grey"], marker="s", z=2)), ("P1_exact", "Certify (P1)", dict(color=OI["vermillion"], marker="o", z=5)),
         ("P2_exact", "Certify (P2)", dict(color=OI["orange"], marker="D", z=4)), ("youden", "Max-Youden", dict(color=OI["blue"], marker="^", z=3)),
         ("default05", "Default 0.5", dict(color=OI["sky"], marker="v", z=3)), ("oracle", "Oracle (non-deployable)", dict(color=OI["green"], marker="P", z=3))]
SN = {"deepdrid": "DeepDRiD", "brset_canon": "BRSET-Canon", "brset_nikon": "BRSET-Nikon", "mbrset": "mBRSET"}
PI = [0.05, 0.10, 0.20]
fig, axs = plt.subplots(2, 3, figsize=(W2, 6.4), constrained_layout=True)
for r, (col, xl) in enumerate([("missed_per1000", "Missed referable" + chr(10) + "per 1,000 screened"), ("referrals_per1000", "Referrals" + chr(10) + "per 1,000 screened")]):
    for c, pi in enumerate(PI):
        ax = axs[r, c]
        for g, st in enumerate(STRATA):
            y0 = 3 - g; w = []
            for i, (rule, lab, sty) in enumerate(RULES):
                row = k[(k.stratum == SN[st]) & (k.rule == rule) & (k.programme_prevalence.astype(float) == pi)].iloc[0]
                v = row[col]
                yy = y0 + 0.22 - 0.09 * i
                if v.strip().lower().startswith("withheld"):
                    w.append(lab.split(" (")[0]); continue
                ax.plot(float(v), yy, sty["marker"], color=sty["color"], ms=4.5, mec="white", mew=0.4, zorder=sty["z"], ls="none", label=lab if (g == 0 and r == 0 and c == 0) else None)
            if w and r == 1 and c == 0:
                pass
            ax.axhline(y0 - 0.5, color=GRID, lw=0.6, zorder=0)
        ax.set_ylim(-0.5, 3.5)
        ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels([SLAB2[s_] for s_ in STRATA] if c == 0 else [])
        ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
        ax.set_xlabel(xl)
        if r == 0: ax.set_title(f"Programme prevalence {int(pi * 100)}%")
        panel_letter(ax, "ABCDEF"[r * 3 + c], dx=-0.04 if c else -0.22)
# withheld marks: the same rules are withheld at every prevalence and in both rows; the mark sits in the free strip above the dots of the stratum
foot = {}
for r, col in enumerate(["missed_per1000", "referrals_per1000"]):
    for c, pi in enumerate(PI):
        ax = axs[r, c]
        for g, st in enumerate(STRATA):
            wl = [lab.split(" (")[0] for rule, lab, sty in RULES
                  if k[(k.stratum == SN[st]) & (k.rule == rule) & (k.programme_prevalence.astype(float) == pi)].iloc[0][col].strip().lower().startswith("withheld")]
            if wl:
                ax.text(0.02, (3 - g + 0.5 + 0.40) / 4, WITHHELD, transform=ax.transAxes, ha="left", va="center", fontsize=SZ["floor"], color=INK2)
                foot.setdefault(st, set()).add(tuple(wl))
assert all(len(v) == 1 for v in foot.values()), "withheld rule set differs between panels"
note = "Withheld: " + "; ".join(f"{SLAB[s]}: {', '.join(sorted(v)[0] if False else list(v)[0])}" for s, v in foot.items())
h, lb = axs[0, 0].get_legend_handles_labels()
fig.legend(h, lb, loc="outside lower center", ncol=3, handletextpad=0.3, columnspacing=1.0)
finish(fig, "fig7_k7", L, extra_keys=["tables/k7_benefit.csv (primary cell D2-effv2s-s0, 144 rows)"])
