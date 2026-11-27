"""Fig 4: Delta_P1 (extra referrals per 1,000 screened) at n* per stratum: primary cell with 95% interval, backbone medians with seed ranges."""
import numpy as np
import matplotlib.pyplot as plt
from style import *
apply_style(); L = Ledger()
fl = flagged_keys()
fig, ax = plt.subplots(figsize=(W2, 3.9), constrained_layout=True)
ax.axvline(10, color=INK2, lw=0.9, ls="--", zorder=1)
ax.text(14, -0.62, "pre-specified H3 margin (10 per 1,000)", ha="left", va="center", fontsize=SZ["tick"], color=INK2)
ax.axvline(0, color=GRID, lw=0.8, zorder=0)
ytick, ylab = [], []
for g, st in enumerate(STRATA):
    y0 = 3 - g
    kp = f"delta_p1.{st}.d2.effv2s.primary.nstar"
    assert kp not in fl
    r = L.row(kp); v, lo, hi = float(r["value"]), fnum(r["ci_low"]), fnum(r["ci_high"])
    assert lo == lo and hi == hi, "withheld interval end in a primary row: print the withheld marker (see fig5_decomp)"
    ax.hlines(y0 + 0.28, lo, hi, color=INK, lw=2.2, zorder=3)
    ax.plot(v, y0 + 0.28, "o", color=INK, ms=7, zorder=4)
    pc = L.v(f"p_cert.{st}.d2.effv2s.{PRIMARY_CELL.lower()}.nstar")
    for i, bb in enumerate(BB):
        k = f"delta_p1.{st}.d2.{bb}.median.nstar"
        rr = L.row(k); m, a, b = float(rr["value"]), float(rr["ci_low"]), float(rr["ci_high"])
        yy = y0 + 0.08 - 0.15 * i
        sty = BBSTYLE[bb]
        ax.hlines(yy, a, b, color=sty["color"], lw=1.4, zorder=2)
        ax.plot(m, yy, sty["marker"], color=sty["color"], ms=5, mec="white", mew=0.4, zorder=3)
    ytick.append(y0 - 0.08); ylab.append(SLAB[st])
    ax.text(665, y0 + 0.14, f"primary: {v:.1f} [{lo:.1f}, {hi:.1f}]\np_cert {pc:.3f}", ha="left", va="center", fontsize=SZ["tick"], color=INK)
ax.set_yticks(ytick); ax.set_yticklabels(ylab)
ax.set_ylim(-0.8, 3.6); ax.set_xlim(-15, 820); ax.set_xticks(range(0, 700, 100))
ax.set_xlabel("$\Delta P_1$ at n*: extra referrals per 1,000 screened (95% interval)")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
handles = [plt.Line2D([], [], color=INK, lw=2.2, marker="o", ms=7, label=f"primary cell ({PRIMARY_CELL}), 95% bootstrap interval")]
handles += [plt.Line2D([], [], color=BBSTYLE[b]["color"], marker=BBSTYLE[b]["marker"], lw=1.4, ms=5, label=f"{BBLAB[b]}: median, seed range") for b in BB]
fig.legend(handles=handles, loc="outside lower center", ncol=2, columnspacing=1.2)
finish(fig, "fig4_delta", L)
