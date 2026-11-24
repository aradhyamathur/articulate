import sys, numpy as np, cv2
sys.path.insert(0, '.')
from articulate.pipeline import Job
from articulate.render import Renderer, sphere_views
from articulate.pose2d import PoseDetector, detect_multiview
from articulate.joints3d import synchronise_flips, triangulate, derive_landmarks
j = Job(sys.argv[1], sys.argv[2]); j.load()
mesh = j.proxy; c = mesh.bounds.mean(0); r = np.linalg.norm(mesh.extents)/2
R = Renderer(mesh, 512); det = PoseDetector()
up = np.array([float(x) for x in sys.argv[4].split(',')])
views = sphere_views(c, r, up, n_az=12, elevations=(-15, 10, 35))
dets = detect_multiview(R, views, mesh.vertices[::10], det, rolls=(0,), keep_images=True)
fl = synchronise_flips(dets); X, info = triangulate(dets, fl); L = derive_landmarks(X)
bones = [("l_shoulder","l_elbow"),("l_elbow","l_wrist"),("r_shoulder","r_elbow"),("r_elbow","r_wrist"),("l_hip","l_knee"),("l_knee","l_ankle"),("r_hip","r_knee"),("r_knee","r_ankle"),("hip","chest"),("chest","head"),("l_hip","r_hip"),("l_shoulder","r_shoulder")]
tiles=[]
for d in dets[12:24:2]:
    img = d['img'].copy(); v = d['view']
    for a,b in bones:
        if np.all(np.isfinite(L[a])) and np.all(np.isfinite(L[b])):
            col=(0,0,255) if a[0]=='l' else (255,0,0) if a[0]=='r' else (0,160,0)
            cv2.line(img, tuple(v.project(L[a]).astype(int)), tuple(v.project(L[b]).astype(int)), col, 3)
    tiles.append(img)
cv2.imwrite(sys.argv[3], np.concatenate(tiles,1))
