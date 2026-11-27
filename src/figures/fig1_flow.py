"""Fig 1: the decision at a new site (diagram; wording from PREREG_P3.md s.2). No data values are plotted."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import *
apply_style(); L = Ledger()
fig, ax = plt.subplots(figsize=(W2, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(2, 58); ax.axis("off")


def box(x, y, w, h, txt, fc, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=INK2, lw=0.9))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=SZ["tick"], fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=1.0, color=INK2, shrinkA=0, shrinkB=0))


c1, c2, c3 = "#F2F2F2", "#DCEBF7", "#FBEBD3"
box(0.5, 40, 26, 16, "Frozen grader and\nsource threshold t0\n(never retrained;\nscores from a bank)", c1)
box(31, 40, 31, 16, "New site or camera:\nsample n patients and\ngrade them (ICDR);\nk = referable patients", c2)
box(67, 40, 32.5, 16, "Exact one-sided test of\nS(t0) < 0.90, level 0.05\nCertificate needs k ≥ 29", c2, True)
arrow((27, 48), (30.5, 48)); arrow((62.5, 48), (66.5, 48))
box(0.5, 10, 30, 20, "Outcome 1: KEEP t0\nk ≥ 29 and t0 ≤ t_c\nt0 is verified at the site\nExtra referrals: 0", c3)
box(35, 10, 30, 20, "Outcome 2: CERTIFY a\nlower threshold t_c\nk ≥ 29 and t0 > t_c\nMay add referrals (ΔP₁ ≥ 0)", c3)
box(69.5, 10, 30, 20, "Outcome 3: DECLINE\nk < 29: no certificate\nt0 is kept and its risk\nis documented;\np_cert is reported", c3)
arrow((76, 39.5), (15.5, 30.5)); arrow((81, 39.5), (50, 30.5)); arrow((90, 39.5), (84.5, 30.5))
ax.text(50, 5.0, "What is graded: n patients at the new site (patient-level labels).  What is promised: a certificate is the exact\n"
        "test result that rejects S(t0) < 0.90 at level 0.05; it is reported with p_cert = P(k ≥ 29) beside the cost ΔP₁.",
        ha="center", va="center", fontsize=SZ["tick"], color=INK, linespacing=1.3)
finish(fig, "fig1_flow", L)
