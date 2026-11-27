"""Fig 6: pr and cr (outcome probabilities of the P2 rule) at n* per stratum, primary cell, with 95% intervals."""
import matplotlib.pyplot as plt
from style import *
apply_style(); L = Ledger(); fl = flagged_keys()
fig, ax = plt.subplots(figsize=(W1, 3.6), constrained_layout=True)
spec = [("pr", "pr: P(certificate and $t_c < t_0$)", OI["vermillion"], "o"), ("cr", "cr: P(certificate and $t_0 \leq t_c$)", OI["blue"], "s")]
yt = []
for g, st in enumerate(STRATA):
    y0 = 3 - g
    for i, (q, lab, col, mk) in enumerate(spec):
        k = f"{q}.{st}.d2.effv2s.{PRIMARY_CELL.lower()}.nstar"
        assert k not in fl
        yy = y0 + 0.14 - 0.28 * i
        if k not in L.rows:  # withheld by the joint filter (OI-017/OI-022, D-S10-1): pr and cr can be inverted to the t0 missed count
            ax.text(0.5, yy, q + ": " + WITHHELD, ha="center", va="center", fontsize=SZ["tick"], color=INK2)
            continue
        r = L.row(k); v, lo, hi = float(r["value"]), fnum(r["ci_low"]), fnum(r["ci_high"])
        ax.hlines(yy, lo, hi, color=col, lw=1.6); ax.plot(v, yy, mk, color=col, ms=5.5, mec="white", mew=0.4, zorder=3, label=lab if g == 0 else None)
    yt.append(y0)
ax.set_yticks(yt); ax.set_yticklabels([SLAB2[s] for s in STRATA]); ax.set_ylim(-0.5, 3.5); ax.set_xlim(-0.03, 1.03)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ax.set_xlabel("Probability at n* (95% interval)")
fig.legend(loc="outside lower center", ncol=1, handletextpad=0.4)
finish(fig, "fig6_risk", L)
