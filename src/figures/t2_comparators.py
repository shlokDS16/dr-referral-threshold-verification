"""T2: comparator rules and what each promises, text from research/prereg/PREREG_P3.md s.2 (checked by assertion against the file)."""
from tabhelp import *
txt = (ROOT / "research/prereg/PREREG_P3.md").read_text(encoding="utf-8")
for must in ["(1) KEEP t0 when k >= 29", "(2) CERTIFY A LOWER THRESHOLD t_c when k >= 29", "(3) DECLINE when k < 29",
             "failure probability exactly 0.05 for every k >= 29", "(1) t0 unchanged; (2) P2 exact order statistic; (3) P1; (4) randomized exact",
             "one-sided Wilson lower-bound rule, shown only for its miss share", "(7) oracle t_s* (non-deployable)", "(8) refer-all and refer-none",
             "(9) maximum-Youden and default-0.5 thresholds"]:
    assert must in txt, must
H = ["Rule", "What it does at a new site", "What it promises"]
R = [
 ["t0 (source threshold)", "Keeps the source-trained threshold unchanged; no local labels.", "Nothing is verified; S(t0) at the site is measured, not guaranteed."],
 ["P1 (exact, proposed)", "With k >= 29 referable patients among n graded: KEEP t0 if the exact one-sided test of S(t0) < 0.90 rejects at level 0.05 and t0 <= t_c; CERTIFY a lower threshold t_c if t0 > t_c; DECLINE when k < 29 (t0 kept, risk documented).", "A certificate is issued only when sensitivity of at least 0.90 is verified at level 0.05; p_cert is reported beside every conditional value."],
 ["P2 (exact order statistic)", "Local exact order-statistic threshold on the same draws.", "Exact order-statistic comparator (PREREG s.2, comparator 2)."],
 ["Randomized exact", "Mixes two adjacent order statistics with probability lambda (accept-or-lower and certify-always forms).", "Failure probability exactly 0.05 for every k >= 29."],
 ["Wilson one-sided", "One-sided Wilson lower-bound rule.", "Shown only for its miss share."],
 ["Maximum Youden; default 0.5", "Thresholds fixed on the source select set.", "No sensitivity guarantee at the new site stated."],
 ["Oracle t_s*", "Threshold using all labels of the stratum.", "Non-deployable reference."],
 ["Refer-all; refer-none", "Degenerate policies.", "Bounds for referrals and misses."],
]
write_table("t2_comparators", H, R, align="p{2.6cm}p{7cm}p{6cm}", note="Source: research/prereg/PREREG_P3.md s.2 (phrases asserted present).")
