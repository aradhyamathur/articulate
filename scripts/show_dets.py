import sys, json, numpy as np, cv2, trimesh
sys.path.insert(0, '.')
from articulate.pipeline import Job
from articulate.render import Renderer, sphere_views
from articulate.pose2d import PoseDetector, detect_multiview
from rtmlib import draw_skeleton
j = Job(sys.argv[1], sys.argv[2]); j.load()
mesh = j.proxy; c = mesh.bounds.mean(0); r = np.linalg.norm(mesh.extents)/2
R = Renderer(mesh, 512)
views = sphere_views(c, r, [0,0,1], n_az=12, elevations=(-15, 10, 35))
dets = detect_multiview(R, views, mesh.vertices[::10], PoseDetector(mode="performance"), keep_images=True)
L = {k: np.array(v) for k, v in json.load(open(sys.argv[2] + '/joints.json'))['landmarks'].items()}
tiles = []
for d in dets[::2][:18]:
    img = draw_skeleton(d['img'].copy(), d['kp'][None], d['score'][None], openpose_skeleton=False, kpt_thr=0.3)
    for k, p in L.items():
        if np.all(np.isfinite(p)) and k[:2] in ('l_','r_'):
            u = d['view'].project(p).astype(int); cv2.circle(img, tuple(u), 4, (0,0,255) if k[0]=='l' else (255,0,0), -1)
    cv2.putText(img, f"{d['mean']:.2f} r{d['roll']}", (10, 30), 0, 0.8, (0, 0, 255), 2)
    tiles.append(img)
rows = [np.concatenate(tiles[i:i+6], 1) for i in range(0, 18, 6)]
cv2.imwrite(sys.argv[3], np.concatenate(rows, 0))
