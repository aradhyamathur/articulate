import sys, json, numpy as np, cv2, trimesh
sys.path.insert(0, '.')
from articulate.render import Renderer, OrthoView, look_at
from articulate.pose2d import fit_view
from articulate.meshio import decimate
m = trimesh.load(sys.argv[1]); m = decimate(m, 250000) if len(m.faces) > 300000 else m
L = {k: np.array(v) for k, v in json.load(open(sys.argv[2]))['landmarks'].items()}
bones = [("l_shoulder","l_elbow"),("l_elbow","l_wrist"),("r_shoulder","r_elbow"),("r_elbow","r_wrist"),("l_hip","l_knee"),("l_knee","l_ankle"),("r_hip","r_knee"),("r_knee","r_ankle"),("hip","chest"),("chest","neck"),("neck","head"),("l_hip","r_hip"),("l_shoulder","r_shoulder"),("l_ankle","l_toe"),("r_ankle","r_toe")]
R = Renderer(m, 600); c = m.bounds.mean(0); tiles = []
for az in (0, 60, 120, 180, 240, 300):
    a = np.radians(az); d = np.array([np.sin(a), -np.cos(a), 0.25])
    v = fit_view(OrthoView(look_at(c + d * 300, c, np.array([0, 0, 1.0])), 50, 600), m.vertices[::5])
    img = R.render(v)[..., ::-1].copy()
    for a_, b_ in bones:
        col = (0, 0, 255) if a_[0] == 'l' else (255, 0, 0) if a_[0] == 'r' else (0, 160, 0)
        cv2.line(img, tuple(v.project(L[a_]).astype(int)), tuple(v.project(L[b_]).astype(int)), col, 3)
    for k in L:
        if k[:2] in ('l_', 'r_') or k in ('neck', 'head', 'waist'): cv2.circle(img, tuple(v.project(L[k]).astype(int)), 5, (0, 200, 255), -1)
    tiles.append(img)
cv2.imwrite(sys.argv[3], np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0))
