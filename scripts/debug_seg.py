import sys, pickle, numpy as np
sys.path.insert(0, '.')
from articulate.pipeline import Job
j = Job(sys.argv[1], sys.argv[2]); j.load(); j.detect_joints(); j.segment()
f = j.seg.fields; g = j.cfg.gap
names = list(f)
for a in range(len(names)):
    for b in range(a+1, len(names)):
        both = (f[names[a]] < -g/2) & (f[names[b]] < -g/2) & j.seg.occ
        if both.sum(): print('overlap', names[a], names[b], both.sum(), j.seg.grid.centers(np.argwhere(both)).mean(0).round(2))
pickle.dump(j.seg, open(sys.argv[2] + '/seg.pkl', 'wb'))
