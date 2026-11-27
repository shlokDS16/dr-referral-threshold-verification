"""FR-A-S21: layout fixes for the generated supplement tables (idempotent): "{}" before a bracket after a line break, and a
rule between policy or backbone blocks. Applies to the generator's text and to the copies under paper/supplement."""
from pathlib import Path
A = Path(__file__).resolve().parents[2]
BS = chr(92)


def replace_once(rel, old, new):
    p = A / rel
    t = p.read_text(encoding="utf-8")
    assert t.count(old) == 1, (rel, old)
    p.write_bytes(t.replace(old, new).encode("utf-8"))


def fix(t):
    t = t.replace(BS + BS + "[" + BS + "NUM", BS + BS + "{}[" + BS + "NUM")
    lines = t.split("\n")
    out = []
    for i, line in enumerate(lines):
        out.append(line)
        row = line.endswith(("]} " + BS + BS, "]} " + BS + BS + "[3pt]"))
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if row and not nxt.startswith((BS + "bottomrule", BS + "midrule")):
            out.append(BS + "midrule")
    return "\n".join(out)


g = A / "src/s21/make_supp_s21.py"
if "s21_layout" not in g.read_text(encoding="utf-8"):
    replace_once("src/s21/make_supp_s21.py", "            fh.write(text)\n",
                 "            sys.path.insert(0, os.path.join(C.ROOT, 'src', 'edits'))\n"
                 "            from s21_fix_shortstack import fix as s21_layout\n"
                 "            fh.write(s21_layout(text))\n")
    if "\nimport sys" not in g.read_text(encoding="utf-8") and "import sys" not in g.read_text(encoding="utf-8"):
        raise SystemExit("generator lacks import sys")
if __name__ == "__main__":
    for f in ("paper/supplement/supp_x26.tex", "paper/supplement/supp_x28.tex", "runs/s21-results/supp_x26.tex",
              "runs/s21-results/supp_x28.tex"):
        p = A / f
        t = fix(p.read_text(encoding="utf-8"))
        p.write_bytes(t.encode("utf-8"))
        print(f, t.count(BS + "midrule"))
