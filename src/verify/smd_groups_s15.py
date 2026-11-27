"""Local check (FR-A-S15, DRR-S01 request): are both groups of every X-23 SMD >= 11 images and >= 11 patients?
Prints booleans only; no count, no value (OI-017/OI-022)."""
import sys, os
import numpy as np
PA = r"<PROJECT_ROOT>\paperA"
sys.path.insert(0, os.path.join(PA, 'analysis', 'p5'))
import expl_mlaudit as E
srcset = ('ddr', 'aptos2019')
res = {}
for bb in E.BACKBONES:
    d = E.load(bb)
    for run in sorted(d['run_id'].unique()):
        g = d[d['run_id'] == run]
        sel = E.src_rows(g, 'select', srcset)
        img = g[g['dataset'].isin(['deepdrid', 'brset', 'mbrset']) & (~g['train_excluded'].astype(bool)) & g['icdr_grade'].notna()].copy()
        img['stratum'] = np.where(img['dataset'] == 'deepdrid', 'DeepDRiD', np.where(img['dataset'] == 'mbrset', 'mBRSET',
                                  img['camera'].map(E.SC.CAM)))
        for lab, f in (('g0', lambda x: x == 0), ('ref', lambda x: x >= 2)):
            a = sel[f(sel['icdr_grade'])]
            ok_a = len(a) >= 11
            for s, q in img[img['stratum'].notna()].groupby('stratum'):
                b = q[f(q['icdr_grade'])]
                ok = (ok_a, len(b) >= 11, b['patient_id'].nunique() >= 11)
                k = (lab, s)
                res[k] = tuple(x and y for x, y in zip(res.get(k, (True, True, True)), ok))
for (lab, s), (oa, ob_img, ob_pat) in sorted(res.items()):
    print(f"x23.smd.{lab} {s}: source group >=11 images {oa}; target group >=11 images {ob_img}; >=11 patients {ob_pat} (all backbones, all runs)")
