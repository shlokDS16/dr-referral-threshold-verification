"""style_template.py: copy to {PROJECT_DIR}/src/figures/style.py and edit the three constants marked EDIT.

Shared style, palette, ledger reader and save helper for every figure script. Numbers come only from the ledger (tables/summary*.csv)
or result files; a missing key raises KeyError; every key read is printed at the end so the figure tracker can list it.
Usage in a figure script:
    from style import apply_style, Ledger, save_fig, W1, W15, W2, OI
    apply_style(); L = Ledger()
    fig, ax = plt.subplots(figsize=(W1, 2.6), constrained_layout=True)
    ax.bar(0, L.v("H1.est"), color=OI["blue"])
    save_fig(fig, "fig_03_accuracy", L)
Windows: run with PYTHONIOENCODING=utf-8; matplotlib comes from the user site-packages, so do not run with python -I.
"""
import csv
import glob
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]          # {PROJECT_DIR} when this file is src/figures/style.py
FIG = ROOT / "figures"
TAB = ROOT / "tables"
FIG.mkdir(exist_ok=True)

# EDIT 1: widths in millimetres. Defaults are Elsevier (single 90, 1.5 column 140, double 190). Use the journal's sizes, or measure
# \columnwidth and \textwidth of the actual class with a test document containing \typeout{\the\columnwidth \the\textwidth}.
W1, W15, W2 = 85 / 25.4, 140 / 25.4, 180 / 25.4     # inches (Frontiers: 85 mm one column, 180 mm two columns)

# Okabe-Ito colour-blind-safe palette (the owner's default). One colour per entity across ALL figures of the paper.
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
# EDIT 2: map every method or entity of the paper to one colour, one marker and one line style (greyscale-safe: vary marker and
# line style, not only hue). The proposed method gets the highest contrast and the highest zorder.
ENTITY = {
    # "proposed": dict(color=OI["vermillion"], marker="o", ls="-", z=5),
    # "baseline_strong": dict(color=OI["blue"], marker="s", ls="--", z=3),
    # "baseline_trivial": dict(color=OI["grey"], marker="^", ls=":", z=2),
}
INK, INK2, GRID = "#222222", "#555555", "#DDDDDD"

# EDIT 3: sizes in points AT PRINT SIZE (figures are drawn at the final width, so there is no later scaling).
# Floor: 7 pt for any text; recommended 9 labels, 8 ticks and legend, 10 panel letters.
SZ = dict(label=9, tick=8, legend=8, panel=10, floor=8)   # journal floor 8 pt wins over the skill floor 7 pt


def apply_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": SZ["tick"], "axes.labelsize": SZ["label"], "axes.titlesize": SZ["label"],
        "xtick.labelsize": SZ["tick"], "ytick.labelsize": SZ["tick"], "legend.fontsize": SZ["legend"],
        "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5,
        "lines.linewidth": 1.4, "savefig.dpi": 300, "figure.dpi": 100,
        "pdf.fonttype": 42, "ps.fonttype": 42,           # real text in vector PDFs: the legibility script can measure it
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})


def panel_letter(ax, letter, dx=-0.12, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=SZ["panel"], fontweight="bold", va="bottom", ha="left")


class Ledger:
    """Reads every tables/summary*.csv. v(key) returns a float, row(key) the whole row. Missing key = KeyError (never invented).
    A key tagged SYNTHETIC in its value or status is refused unless allow_synthetic=True (preview figures only)."""

    def __init__(self, allow_synthetic=False):
        self.rows, self.used, self.allow_synthetic = {}, [], allow_synthetic
        for f in sorted(glob.glob(str(TAB / "summary*.csv"))):
            with open(f, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    self.rows[r["key"].strip()] = r

    def row(self, k):
        if k not in self.rows:
            raise KeyError("ledger key missing: " + k + " (report it to the derived-keys step; do not type a number)")
        r = self.rows[k]
        if not self.allow_synthetic and "SYNTHETIC" in (r.get("status", "") + r.get("value", "")).upper():
            raise ValueError("synthetic ledger row used in a final figure: " + k)
        self.used.append(k)
        return r

    def v(self, k, field="value"):
        return float(self.row(k)[field])


def save_fig(fig, name, ledger=None, outdir=None):
    """Write PNG (300 dpi) and vector PDF; print the pixel width so the caller can compare it with the target width."""
    outdir = Path(outdir or FIG)
    outdir.mkdir(exist_ok=True)
    fig.savefig(outdir / (name + ".png"), dpi=300)
    fig.savefig(outdir / (name + ".pdf"))
    w_in = fig.get_size_inches()[0]
    print(f"saved {name}: width {w_in * 25.4:.1f} mm ({w_in * 300:.0f} px at 300 dpi)")
    if ledger is not None:
        print("ledger keys used:", ", ".join(sorted(set(ledger.used))))
    plt.close(fig)


# ---- Paper A additions -------------------------------------------------------------------------------------------------
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
STRATA = ["deepdrid", "brset_canon", "brset_nikon", "mbrset"]
SLAB = {"deepdrid": "DeepDRiD", "brset_canon": "BRSET, Canon camera", "brset_nikon": "BRSET, Nikon camera", "mbrset": "mBRSET"}
SLAB2 = {"deepdrid": "DeepDRiD", "brset_canon": "BRSET,\nCanon camera", "brset_nikon": "BRSET,\nNikon camera", "mbrset": "mBRSET"}
# stratum names as in planning_crosscheck / shared files
SNAME = {"DeepDRiD": "deepdrid", "BRSET-Canon": "brset_canon", "BRSET-Nikon": "brset_nikon", "mBRSET": "mbrset"}
BB = ["convnext_tiny", "dinov2_vitb14", "effv2s", "retfound"]
BBLAB = {"convnext_tiny": "ConvNeXt-T", "dinov2_vitb14": "DINOv2 ViT-B", "effv2s": "EfficientNetV2-S", "retfound": "RETFound"}
# one colour + marker per backbone, all figures
BBSTYLE = {"convnext_tiny": dict(color=OI["blue"], marker="s"), "dinov2_vitb14": dict(color=OI["green"], marker="^"),
           "effv2s": dict(color=OI["vermillion"], marker="o"), "retfound": dict(color=OI["purple"], marker="D")}
PRIMARY_CELL = "D2-effv2s-s0"
WITHHELD = "withheld (OI-017/OI-022)"
H3_LABEL = "pre-specified H3 margin (10 per 1,000)"


def flagged_keys():
    """Keys with a not_evaluable_few_certificates flag (kept out of main figures)."""
    import pandas as pd
    return set(pd.read_csv(TAB / "ledger_flags.csv").key)


def load_all():
    import pandas as pd
    fr = [pd.read_csv(f) for f in sorted(glob.glob(str(TAB / "summary*.csv")))]
    df = pd.concat(fr, ignore_index=True)
    for c in ("ci_low", "ci_high"):   # D-S10-4: an interval end may read "withheld"; it becomes NaN and is not drawn
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def fnum(x):
    """float of a ledger field; "withheld" or blank gives NaN (not drawn)."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _same_text_pair(p):
    import re
    m = re.match(r"overlap: '(.*)' x '(.*)'$", p)
    return bool(m) and m.group(1) == m.group(2)


def finish(fig, name, L, extra_keys=()):
    """Overlap check (must be empty), width assert, save, print keys used."""
    from fig_overlap import check_overlaps
    fig.canvas.draw()
    probs = [p for p in check_overlaps(fig) if not _same_text_pair(p)]   # legend texts are enumerated twice by findobj: identical-text pairs are artefacts
    print("check_overlaps findings:", len(probs))
    for p in probs:
        print("  ", p)
    # smallest font in the figure
    fs = min(t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip())
    print(f"smallest font {fs} pt at print size")
    assert fs >= SZ["floor"], "text below the 8 pt journal floor"
    if extra_keys:
        print("files/rows used:", "; ".join(extra_keys))
    save_fig(fig, name, L)
    return len(probs)
