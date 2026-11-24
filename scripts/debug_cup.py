import sys, numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, '.')
from articulate.pipeline import Job
j = Job(sys.argv[1], sys.argv[2]); j.load(); j.detect_joints()
j.segment()
seg = j.seg; g = j.cfg.gap
for js in j.specs:
    if js.name not in sys.argv[3].split(','): continue
    P = seg.part_names.index(js.parent)
    m = seg.occ & (seg.fields[js.parent] < -g/2)
    cc, k = ndi.label(m)
    sizes = np.bincount(cc.ravel())
    sd = js.stem_dir if js.stem_dir is not None else -js.n
    for f in (0, 1, 2, 4, 8):
        q = js.c + sd * (js.Rk + g + f * seg.grid.pitch)
        i = tuple(np.clip(seg.grid.to_index(q), 0, np.array(seg.grid.shape) - 1))
        own = {n: round(float(seg.fields[n][i]), 2) for n in seg.part_names if seg.fields[n][i] < 0.5}
        print(js.name, f, 'cc', cc[i], 'size', sizes[cc[i]] if cc[i] else 0, 'main', sizes[1:].max(), own, 'label', seg.labels[i])
