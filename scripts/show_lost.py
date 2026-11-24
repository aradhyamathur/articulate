import sys, json, glob, os, numpy as np, trimesh, cv2
sys.path.insert(0, '.')
from articulate.render import Renderer, OrthoView, look_at
from articulate.pose2d import fit_view
from articulate.export import palette
out = sys.argv[1]; dst = sys.argv[2]
rep = json.load(open(out + '/report.json')); rig = json.load(open(out + '/rig.json'))
ms = [trimesh.load(f) for f in sorted(glob.glob(out + '/parts/*.stl'))]
R = Renderer(ms[0], 700); R.set_meshes(ms, palette(len(ms)))
up = np.array(rig['frame']['up']); fwd = np.array(rig['frame']['forward'])
C = np.array([c['center'] for c in rep['fidelity']['uncovered_clusters']])
V = np.concatenate([m.vertices[::20] for m in ms]); c = V.mean(0)
tiles = []
for az in (0, 90, 180, 270):
    a = np.radians(az); d = np.cos(a) * fwd + np.sin(a) * np.cross(up, fwd)
    v = fit_view(OrthoView(look_at(c + d * 200, c, up), 50, 700), V)
    img = R.render(v)[..., ::-1].copy()
    for k, p in enumerate(C):
        u = v.project(p).astype(int); cv2.circle(img, tuple(u), 14, (0, 0, 255), 2); cv2.putText(img, str(k), tuple(u + 12), 0, 0.6, (0, 0, 255), 2)
    tiles.append(img)
cv2.imwrite(dst, np.concatenate(tiles, 1))
