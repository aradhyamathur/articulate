import sys, numpy as np
sys.path.insert(0, '.')
from articulate.pipeline import Job
from articulate.joints3d import body_frame
from articulate.rig import build_specs
from articulate.segment import Segmentation, segment_map
j = Job(sys.argv[1], sys.argv[2]); j.load(); j.detect_joints()
L = j.L; fr = body_frame(L)
seg = Segmentation(j.proxy, L, j.cfg, log=lambda m: None)
po = segment_map(j.cfg.joints); seg.watershed(po)
specs = build_specs(L, fr, seg, po, j.cfg, log=lambda m: None)
js = [x for x in specs if x.name == 'l_knee'][0]
pts = {'c': js.c, 'tongue_up': js.c + js.n * 1.0, 'tongue_dn': js.c - js.n * 1.0, 'below': js.c + js.n * 3}
def show(stage):
    out = []
    for k, p in pts.items():
        i = tuple(np.clip(seg.grid.to_index(p), 0, np.array(seg.grid.shape) - 1))
        out.append(f"{k}={seg.part_names[seg.labels[i]-1] if seg.labels[i] else '-'}")
    print(stage, ' '.join(out))
show('watershed')
names = seg.part_names
for s in specs:
    seg.apply_joint_zones([s])
    if s.name in ('l_hip', 'l_knee', 'waist'): show('after ' + s.name)
seg.cleanup(); show('cleanup')
