import sys, numpy as np, cv2, trimesh
sys.path.insert(0, '.')
from articulate.render import Renderer, sphere_views
from articulate.pose2d import fit_view
from rtmlib import BodyWithFeet, Wholebody, draw_skeleton
m = trimesh.load(sys.argv[1]); 
if len(m.faces) > 400000:
    from articulate.meshio import decimate; m = decimate(m, 300000)
R = Renderer(m, 640)
vs = sphere_views(m.bounds.mean(0), np.linalg.norm(m.extents)/2, [0,0,1], n_az=8, elevations=(10,))
rows = []
for mode in ['balanced', 'performance']:
    model = BodyWithFeet(mode=mode, backend='onnxruntime', device='cpu')
    tiles = []
    for v in vs:
        v = fit_view(v, m.vertices[::10])
        col, dep = R.render(v, depth=True)
        img = col[..., ::-1].copy(); img[dep == 0] = (150, 150, 150)
        k, s = model(img)
        tiles.append(draw_skeleton(img.copy(), k, s, openpose_skeleton=False, kpt_thr=0.3) if len(k) else img)
        cv2.putText(tiles[-1], f"{mode[:4]} {np.mean(s[0]) if len(k) else 0:.2f}", (10, 30), 0, 0.9, (0, 0, 255), 2)
    rows.append(np.concatenate(tiles, 1))
cv2.imwrite(sys.argv[2], cv2.resize(np.concatenate(rows, 0), None, fx=0.5, fy=0.5))
