import sys, numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, '.')
from articulate.pipeline import Job
j = Job(sys.argv[1], sys.argv[2]); j.load(); j.detect_joints(); j.segment()
seg = j.seg; g = j.cfg.gap
P = np.array([float(x) for x in sys.argv[3].split(',')])
for lvl in (0.0, -g/2):
    for n in seg.part_names:
        m = seg.occ & (seg.fields[n] < lvl)
        cc, k = ndi.label(m)
        idx = seg.grid.to_index(P)
        # components within 3mm of P
        r = int(3 / seg.grid.pitch)
        sub = cc[idx[0]-r:idx[0]+r, idx[1]-r:idx[1]+r, idx[2]-r:idx[2]+r]
        ids = [i for i in np.unique(sub) if i]
        if ids:
            sizes = np.bincount(cc.ravel())
            print(f'level {lvl:.3f} {n}: comps near P: {[(i, sizes[i]) for i in ids]}, main size {sizes[1:].max()}')
lab = seg.labels
idx = seg.grid.to_index(P); r = int(3 / seg.grid.pitch)
print('voxel labels near P:', {seg.part_names[i-1]: c for i, c in zip(*np.unique(lab[idx[0]-r:idx[0]+r, idx[1]-r:idx[1]+r, idx[2]-r:idx[2]+r], return_counts=True)) if i})
