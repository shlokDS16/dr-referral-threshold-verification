r"""F4 (FR-A-S09; DEVIATIONS D-S09-4; gate audit P4-2026-11-25 finding F4).

DeepDRiD is an open set (PROJECT.md data line); the engine's shared writer sent it through the credentialed withholding
rule, so its S(t0) is blank in 16 of 34 cells. This script copies the exact DeepDRiD S(t0) and its Clopper-Pearson
interval from the local engine outputs runs/p4-<cell>/table1.csv into results/p4_open/deepdrid_s_t0.csv. The engine is
unchanged. Only the DeepDRiD row is read and written; no credentialed stratum is touched.
"""
import csv, glob, os

ROOT = r"<PROJECT_ROOT>\paperA"
COLS = ("N_patients", "K_referable", "S_t0", "S_t0_lo95", "S_t0_hi95", "S_t0_lower1")


def main():
    out = []
    for d in sorted(glob.glob(os.path.join(ROOT, "runs", "p4-D[24]-*"))):
        p = os.path.join(d, "table1.csv")
        if not os.path.isfile(p):
            continue
        cell = os.path.basename(d)[3:]
        with open(p, encoding="utf8") as fh:
            row = next(r for r in csv.DictReader(fh) if r["stratum"] == "DeepDRiD")
        out.append(dict(cell_id=cell, stratum="DeepDRiD", **{c: row[c] for c in COLS},
                        missed_at_t0=round(int(row["K_referable"]) * (1 - float(row["S_t0"])))))
    os.makedirs(os.path.join(ROOT, "results", "p4_open"), exist_ok=True)
    path = os.path.join(ROOT, "results", "p4_open", "deepdrid_s_t0.csv")
    with open(path, "w", encoding="utf8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    below = sum(1 for o in out if float(o["S_t0"]) < 0.90)
    print(f"cells {len(out)}; DeepDRiD S(t0) below 0.90 in {below}; range "
          f"{min(float(o['S_t0']) for o in out):.4f} to {max(float(o['S_t0']) for o in out):.4f}")


if __name__ == "__main__":
    main()
