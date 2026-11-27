"""Writes research/prereg/CELLS_DECLARED.csv: the FULL planned grid (SCOREBANK-SPEC.md s.2 and scorebank_config.json queue).
status_at_freeze = present if the run_id is a row of shared/scorebank/runs/RUN_TABLE.csv, else pending.
D1 deepdrid_src is not declared (DeepDRiD is its source). Run once, before the freeze; reads no scores and no labels.
Usage: python -I analysis/p3/make_cells_declared.py <RUN_TABLE.csv> <out.csv>
"""
import csv, sys

BB_D2 = (("convnext_tiny", range(5)), ("effv2s", range(3)), ("dinov2_vitb14", range(3)), ("retfound", range(3)))
BB_D4 = (("convnext_tiny", range(3)), ("dinov2_vitb14", range(1)))
BS = "\\"


def grid():
    out = []
    for bb, seeds in BB_D2:
        for s in seeds:
            out.append(("D2-%s-s%d" % (bb, s), "pooled_public", bb, s, "", "%s__pooled_public__s%d" % (bb, s)))
    for bb, seeds in BB_D4:
        for s in seeds:
            for f in range(5):
                out.append(("D4-%s-s%d-f%d" % (bb, s, f), "brset_src_cv", bb, s, f, "%s__brset_src_cv__s%df%d" % (bb, s, f)))
    return out


def main(run_table, out):
    present = {r["run_id"] for r in csv.DictReader(open(run_table, newline=""))}
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["cell_id", "design", "backbone", "seed", "fold", "source_run_dir", "status_at_freeze"])
        for cid, d, bb, s, fo, rid in grid():
            w.writerow([cid, d, bb, s, fo, ".." + BS + "shared" + BS + "scorebank" + BS + "runs" + BS + rid,
                        "present" if rid in present else "pending"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
