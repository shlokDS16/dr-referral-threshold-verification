"""Write paper/common/numbers.tex from the Paper A ledgers (FR-A-S14, NUM contract paper/NUM_CONTRACT.md).

One \\NUMdef{key}{value} per ledger row, plus key.lo / key.hi for rows with an interval. Rows listed in
tables/ledger_withheld.csv (OI-017/OI-022) and rows flagged in tables/ledger_flags.csv are emitted as
\\NUMblock{key}{reason}: any use in the manuscript stops the build. Exploratory rows whose value is a band only
(description "band only (...): a-b") are emitted as key.band. Credentialed (BRSET, mBRSET) counts of 1 to 10 are
written S. Rounding: the ledger's own `rounding` column (decimal places).

Usage: python src/tables/make_numbers_tex.py [--check]   (--check: verify only, write nothing)
"""
import csv
import io
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TABLES = os.path.join(ROOT, "tables")
LEDGERS = ["summary.csv", "summary_secondary.csv", "summary_derived.csv", "summary_exploratory.csv"]
# P6 display rows added by script (one file per writer seat): tables/summary_p6_<seat>.csv
import glob as _g
LEDGERS += sorted(os.path.basename(x) for x in _g.glob(os.path.join(TABLES, "summary_p6_*.csv")))
# FR-A-S21 post hoc rows (src/s21), last so that earlier lines of numbers.tex keep their order
if os.path.exists(os.path.join(TABLES, "summary_s21.csv")):
    LEDGERS.append("summary_s21.csv")
OUT = os.path.join(ROOT, "paper", "common", "numbers.tex")
COUNT_UNITS = {"count", "patients", "images"}
BAND_RE = re.compile(r"band only[^:]*:\s*(-?\d+(?:\.\d+)?)\s*-\s*(-?\d+(?:\.\d+)?)")
# X-22 bands carry a plus sign ("+0.01-0.03", "+>0.03"): they get key.band beside the existing blocked key
SIGNED_RE = re.compile(r"band only[^:]*:\s*\+(?:(\d+\.\d+)\s*-\s*(\d+\.\d+)|([<>])\s*(\d+\.\d+))\s*$")
# FR-A-S21 X-25 credentialed margin reading (a word, never a value) -> key.reading
READING_RE = re.compile(r"^reading only[^:]*:\s*(above|not above)\s*$")


def signed_band(m, dec):
    if m.group(1):
        return f"$+${fmt(m.group(1), dec)} to $+${fmt(m.group(2), dec)}"
    word = "above" if m.group(3) == ">" else "below"
    return f"{word} $+${fmt(m.group(4), dec)}"


def fmt(x, dec):
    v = float(x)
    if math.isnan(v):
        raise ValueError("nan")
    d = int(dec) if str(dec).strip() != "" else 3
    s = f"{abs(v):,.{d}f}" if d == 0 else f"{abs(v):.{d}f}"
    if float(s.replace(",", "")) == 0:
        return s  # no negative zero
    return ("$-$" + s) if v < 0 else s


def credentialed(row):
    return "brset" in (row.get("cohort") or "").lower()


def small_count(row):
    if (row.get("unit") or "").strip().lower() not in COUNT_UNITS or not credentialed(row):
        return False
    try:
        v = float(row["value"])
    except (TypeError, ValueError):
        return False
    return 1 <= v <= 10


def load(name):
    p = os.path.join(TABLES, name)
    with io.open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build():
    blocked = {}
    for r in load("ledger_withheld.csv"):
        blocked[r["key"]] = "withheld (OI-017/OI-022)"
    for r in load("ledger_flags.csv"):
        blocked.setdefault(r["key"], "flagged " + r["flag"])
    lines, seen, nsupp, nband = [], set(), 0, 0
    for led in LEDGERS:
        lines.append(f"% ---- {led}")
        for r in load(led):
            k = r["key"]
            if k in seen:
                raise SystemExit(f"duplicate key across ledgers: {k}")
            seen.add(k)
            if k in blocked:
                lines.append(f"\\NUMblock{{{k}}}{{{blocked[k]}}}")
                continue
            dec = r.get("rounding", "")
            val = (r.get("value") or "").strip()
            if val == "":
                rd = READING_RE.search(r.get("description") or "")
                if rd and led == "summary_s21.csv":
                    lines.append(f"\\NUMdef{{{k}.reading}}{{{rd.group(1)}}}")
                    continue
                m = BAND_RE.search(r.get("description") or "")
                if m:
                    lines.append(f"\\NUMdef{{{k}.band}}{{{fmt(m.group(1), dec)} to {fmt(m.group(2), dec)}}}")
                    nband += 1
                else:
                    lines.append(f"\\NUMblock{{{k}}}{{no value in ledger}}")
                    sm = SIGNED_RE.search(r.get("description") or "")
                    if sm and k.startswith("expl.x22."):
                        lines.append(f"\\NUMdef{{{k}.band}}{{{signed_band(sm, dec)}}}")
                        nband += 1
                continue
            if small_count(r):
                lines.append(f"\\NUMdef{{{k}}}{{S}}")
                nsupp += 1
                continue
            for suf, c in (("", val), (".lo", (r.get("ci_low") or "").strip()), (".hi", (r.get("ci_high") or "").strip())):
                if c == "":
                    continue
                try:
                    lines.append(f"\\NUMdef{{{k}{suf}}}{{{fmt(c, dec)}}}")
                except ValueError:
                    lines.append(f"\\NUMblock{{{k}{suf}}}{{ledger text: {re.sub(r'[^A-Za-z0-9 ._-]', '', c)[:60]}}}")
    for k in blocked:
        if k not in seen:
            lines.append(f"\\NUMblock{{{k}}}{{{blocked[k]}}}")
    head = ["% GENERATED by src/tables/make_numbers_tex.py from tables/*.csv. Never edit by hand; rerun the generator.",
            f"% rows {len(seen)}; blocked {len(blocked)}; small counts suppressed {nsupp}; bands {nband}"]
    return head + lines, len(seen), len(blocked), nsupp, nband


def main():
    lines, n, nb, ns, nband = build()
    text = "\n".join(lines) + "\n"
    if "--check" not in sys.argv:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    print(f"rows {n} blocked {nb} suppressed {ns} bands {nband} -> {OUT}")


if __name__ == "__main__":
    main()
