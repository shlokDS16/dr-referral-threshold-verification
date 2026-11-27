"""Fig 2: realized sensitivity S(t0) of the source threshold per cell, by stratum and backbone (D2 cells)."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from style import *
apply_style(); L = Ledger()
allr = load_all()
op = pd.read_csv(ROOT / "results/p4_open/deepdrid_s_t0.csv")
op = op[op.cell_id.str.startswith("D2")].copy()
op["bb"] = op.cell_id.str.extract(r"D2-(.+)-s\d+")[0]
fig, axs = plt.subplots(1, 4, figsize=(W2, 3.2), sharey=True, constrained_layout=True)
used = []
for j, (ax, st) in enumerate(zip(axs, STRATA)):
    ax.axhline(0.90, color=INK2, lw=0.8, ls="--", zorder=1)
    ax.set_title(SLAB2[st], fontsize=SZ["label"], pad=14)
    ax.set_xlim(-0.6, 3.6); ax.set_xticks(range(4))
    ax.set_xticklabels(["CN", "DN", "EV", "RF"])
    panel_letter(ax, "ABCD"[j], dx=0.0 if j else -0.02, dy=1.0)
    for i, bb in enumerate(BB):
        sty = BBSTYLE[bb]
        if st == "deepdrid":
            r = op[op.bb == bb].sort_values("cell_id")
            y, lo, hi = r.S_t0.values, r.S_t0_lo95.values, r.S_t0_hi95.values
            used.append(f"results/p4_open/deepdrid_s_t0.csv ({len(r)} D2 rows, {bb})")
            med = np.median(y)
        else:
            r = allr[allr.key.str.match(rf"s_t0\.{st}\.d2\.{bb}\.d2-{bb}-s\d+\.cell")]
            m = allr[allr.key == f"s_t0.{st}.d2.{bb}.median.cell"]
            y, lo, hi = r.value.values, r.ci_low.values, r.ci_high.values
            for k in list(r.key) + list(m.key): L.row(k)
            med = float(m.value.iloc[0]) if len(m) else (np.median(y) if len(y) else np.nan)
        if len(y) == 0 and st == "brset_nikon":
            continue
        if len(y) == 0:
            ax.text(i, 0.76, WITHHELD, rotation=90, ha="center", va="center", fontsize=SZ["tick"], color=INK2)
            continue
        off = np.linspace(-0.22, 0.22, len(y)) if len(y) > 1 else [0]
        ax.errorbar(np.array(off) + i, y, yerr=[y - lo, hi - y], fmt="none", ecolor=sty["color"], elinewidth=0.9, capsize=0, alpha=0.8, zorder=2)
        ax.scatter(np.array(off) + i, y, s=16, marker=sty["marker"], color=sty["color"], edgecolor="white", linewidth=0.4, zorder=3)
        ax.hlines(med, i - 0.34, i + 0.34, color=INK, lw=1.6, zorder=4)
    if st == "brset_nikon":
        ax.text(1.5, 0.95, "S(t0) withheld\nfor all cells\n(OI-017)", ha="center", va="center", fontsize=SZ["tick"], color=INK2)
    ax.set_ylim(0.55, 1.02)
    ax.tick_params(axis="x", length=2)
axs[0].set_ylabel("S(t0), 95% Clopper-Pearson")
axs[0].text(3.55, 0.905, "target 0.90", ha="right", va="bottom", fontsize=SZ["floor"], color=INK2)
handles = [plt.Line2D([], [], color=BBSTYLE[b]["color"], marker=BBSTYLE[b]["marker"], ls="", ms=5, label=f"{abbr} {BBLAB[b]}")
           for b, abbr in zip(BB, ["CN", "DN", "EV", "RF"])]
handles += [plt.Line2D([], [], color=INK, lw=1.6, label="median over seeds"), plt.Line2D([], [], color=INK2, ls="--", lw=0.8, label="target 0.90")]
fig.legend(handles=handles, loc="outside lower center", ncol=3, columnspacing=1.2, handletextpad=0.4)
finish(fig, "fig2_s_t0", L, used[:1])
