"""Fig 5: accounting decomposition of Delta_P1 at n* (primary cell): -offset + discreteness + information cost = Delta_P1."""
import math
import matplotlib.pyplot as plt
from style import *
apply_style(); L = Ledger(); fl = flagged_keys()
comp = [("offset", "$-$ offset", -1, OI["sky"], "s"), ("discreteness", "discreteness", 1, OI["orange"], "^"),
        ("infocost", "information cost", 1, OI["green"], "D"), ("delta_p1", "$\Delta P_1$ (sum of the three)", 1, INK, "o")]
fig, ax = plt.subplots(figsize=(W2, 3.8), constrained_layout=True)
ax.axvline(0, color=INK2, lw=0.8)
yt, yl = [], []
for g, st in enumerate(STRATA):
    y0 = 3 - g
    for i, (q, lab, sg, col, mk) in enumerate(comp):
        k = f"{q}.{st}.d2.effv2s.{PRIMARY_CELL.lower()}.nstar"
        assert k not in fl
        r = L.row(k); v, lo, hi = sg * float(r["value"]), sg * fnum(r["ci_low"]), sg * fnum(r["ci_high"])
        yy = y0 + 0.30 - 0.20 * i
        # FR-A-S15: a withheld interval end is NaN; min/max with NaN return the other end (printed equal ends). Draw no bar
        # and print the withheld marker instead of either end (OI-017/OI-022).
        if math.isnan(lo) or math.isnan(hi):
            txt = f"{v:.1f} [interval withheld]"   # caption names the rule (OI-017/OI-022)
        else:
            lo, hi = min(lo, hi), max(lo, hi)
            ax.hlines(yy, lo, hi, color=col, lw=2.2 if q == "delta_p1" else 1.5)
            txt = f"{v:.1f} [{lo:.1f}, {hi:.1f}]"
        ax.plot(v, yy, mk, color=col, ms=7 if q == "delta_p1" else 5.5, mec="white", mew=0.4, zorder=3, label=lab if g == 0 else None)
        ax.text(540, yy, txt, va="center", ha="left", fontsize=SZ["tick"])
    yt.append(y0 + 0.0); yl.append(SLAB2[st])
    if g < 3: ax.axhline(y0 - 0.5, color=GRID, lw=0.6)
ax.set_yticks(yt); ax.set_yticklabels(yl); ax.set_ylim(-0.5, 3.55); ax.set_xlim(-280, 800)
ax.set_xticks(range(-200, 600, 100))
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ax.set_xlabel("Contribution to $\Delta P_1$ at n*: referrals per 1,000 screened (95% interval)")
ax.text(540, 3.52, "value [95% interval]", ha="left", va="bottom", fontsize=SZ["tick"], color=INK2)
fig.legend(loc="outside lower center", ncol=4, columnspacing=1.2)
finish(fig, "fig5_decomp", L)
