import sys, pickle, numpy as np, manifold3d as m3
sys.path.insert(0, '.')
from articulate.pipeline import Job
from articulate import build as B
j = Job(sys.argv[1], sys.argv[2]); j.load(); j.detect_joints(); j.segment()
orig = B.handle_strays
def dbg(parts, solid, gap, log=print, rel_drop=2e-5):
    names = list(parts); total = solid.volume()
    for name in names:
        comps = sorted(parts[name].decompose(), key=lambda c: -c.volume())
        for S in comps[1:]:
            v = S.volume()
            if v < rel_drop * total: continue
            gaps = {o: S.min_gap(comps[0] if o == name else parts[o], 4 * gap) for o in names}
            best = min(gaps, key=gaps.get)
            print(name, f'v={v:.3f} tris={S.num_tri()}', 'best', best, f'{gaps[best]:.3f}', 'self', f"{gaps[name]:.3f}")
    return orig(parts, solid, gap, log)
B.handle_strays = dbg
j.build()
