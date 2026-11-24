import sys, numpy as np
sys.path.insert(0, '.')
from articulate.pipeline import Job
j = Job(sys.argv[1], sys.argv[2]); j.load(); j.detect_joints(); j.segment()
seg = j.seg; g = j.cfg.gap
js = [x for x in j.specs if x.name == sys.argv[3]][0]
print('c', js.c.round(2), 'n', js.n.round(2), 'a', js.a.round(2), 'w', js.w, 'Rk', js.Rk)
for s in np.linspace(-2.2, 2.2, 9):
    for h in (-1.0, 0.0, 1.0):
        q = js.c + s * js.a + h * js.n
        i = tuple(np.clip(seg.grid.to_index(q), 0, np.array(seg.grid.shape) - 1))
        own = min(seg.part_names, key=lambda n: seg.fields[n][i])
        print(f's={s:+.2f} h={h:+.1f} occ={int(seg.occ[i])} label={seg.part_names[seg.labels[i]-1] if seg.labels[i] else "-"} own={own} phi={js.phi(q[None])[0]:+.2f}', end=' | ')
    print()
