r"""Additions-only check of paper/common/numbers.tex against a saved copy: python -I check_numbers_diff.py <before.tex>."""
import io, os, sys, collections

NEW = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'paper', 'common', 'numbers.tex')
MARK = chr(92) + 'NUM'


def macros(path):
    return [ln for ln in io.open(path, encoding='utf-8').read().splitlines() if ln.startswith(MARK)]


def name(ln):
    return ln.split('{', 1)[1].split('}', 1)[0]


def main():
    a, b = macros(sys.argv[1]), macros(NEW)
    gone = collections.Counter(a) - collections.Counter(b)
    add = collections.Counter(b) - collections.Counter(a)
    dup = [k for k, v in collections.Counter(map(name, b)).items() if v > 1]
    old = set(map(name, a))
    redef = [name(ln) for ln in add if name(ln) in old]
    other = [ln for ln in add if not name(ln).startswith(('expl.s21.', 'expl.x22.'))]
    print('macros before %d after %d | removed or changed %d | added %d (x22 band %d, s21 %d) | added elsewhere %d | redefined %d | duplicate names %d'
          % (len(a), len(b), sum(gone.values()), sum(add.values()), sum(name(ln).startswith('expl.x22.') for ln in add),
             sum(name(ln).startswith('expl.s21.') for ln in add), len(other), len(redef), len(dup)))
    sys.exit(1 if gone or redef or dup or other else 0)


if __name__ == '__main__':
    main()
