import sys, json, numpy as np, trimesh, cv2
sys.path.insert(0, '.')
from articulate.render import Renderer, OrthoView, look_at
from articulate.export import palette
out, jn, dst = sys.argv[1], sys.argv[2], sys.argv[3]
rig = json.load(open(out + '/rig.json')); J = {j['name']: j for j in rig['joints']}[jn]
c = np.array(J['center']); n = np.array(J['normal']); R0 = J['zone_radius'] * 2.2
box = trimesh.creation.box(extents=[2 * R0] * 3); box.apply_translation(c)
cols = {J['parent']: (0.9, 0.55, 0.3), J['child']: (0.35, 0.6, 0.95)}
ms, cl = [], []
for name in rig['parts'] + rig['pins']:
    m = trimesh.load(f'{out}/parts/{name}.stl')
    if np.any(m.bounds[1] < c - R0) or np.any(m.bounds[0] > c + R0): continue
    m = m.slice_plane(c - R0 * np.eye(3), np.eye(3)).slice_plane(c + R0 * np.eye(3), -np.eye(3))
    if len(m.faces) == 0: continue
    ms.append(m); cl.append(cols.get(name, (0.3, 0.3, 0.3) if name.startswith('pin') else (0.75, 0.75, 0.75)))
up = np.array(rig['frame']['up']); fwd = np.array(rig['frame']['forward'])
R = Renderer(ms[0], 500); R.set_meshes(ms, cl)
tiles = []
for az in (0, 90, 180, 270):
    a = np.radians(az); d = np.cos(a) * fwd + np.sin(a) * np.cross(up, fwd)
    v = OrthoView(look_at(c + d * 100, c, up), R0, 500)
    img = R.render(v)[..., ::-1].copy()
    p0 = v.project(c).astype(int); p1 = v.project(c + n * R0 * 0.6).astype(int)
    cv2.arrowedLine(img, tuple(p0), tuple(p1), (0, 0, 255), 2)
    tiles.append(img)
cv2.imwrite(dst, np.concatenate(tiles, 1))
