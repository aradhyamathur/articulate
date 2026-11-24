import sys, time, numpy as np, cv2, pickle
sys.path.insert(0,'.')
from articulate.meshio import load_solid, to_trimesh
from articulate.render import Renderer, sphere_views
from articulate.pose2d import PoseDetector, detect_multiview
from articulate.joints3d import synchronise_flips, triangulate, derive_landmarks, body_frame, refine_landmarks
from articulate.skeleton import HALPE, DEFAULT_JOINTS
path, out = sys.argv[1], sys.argv[2]
M, raw = load_solid(path, log=print)
mesh = to_trimesh(M)
c = mesh.bounds.mean(0); r = np.linalg.norm(mesh.extents)/2
up = np.eye(3)[np.argmax(mesh.extents)]  # only a prior for camera placement
R = Renderer(mesh, 512)
views = sphere_views(c, r, up, n_az=12, elevations=(-15, 10, 35))
t=time.time()
dets = detect_multiview(R, views, mesh.vertices, PoseDetector(), log=None)
print('detect', len(dets), f'{time.time()-t:.1f}s')
flips = synchronise_flips(dets, log=print)
X, info = triangulate(dets, flips)
for n,i in zip(HALPE, info): print(f'{n:12s}', i)
L = derive_landmarks(X); fr = body_frame(L)
L2, radii = refine_landmarks(mesh, L, fr, DEFAULT_JOINTS + ['l_ankle','r_ankle'], log=print)
pickle.dump(dict(X=X, info=info, L=L2, frame=fr, radii=radii), open(out+'.pkl','wb'))
# overlay
tiles=[]
for d in dets[::3][:8]:
    v=d['view']; img=R.render(v)[..., ::-1].copy()
    for name,p in L2.items():
        if not np.all(np.isfinite(p)): continue
        u=v.project(p).astype(int); cv2.circle(img,tuple(u),5,(0,0,255) if name.startswith('l_') else (255,0,0) if name.startswith('r_') else (0,160,0),-1)
    tiles.append(img)
cv2.imwrite(out+'.jpg', np.concatenate([np.concatenate(tiles[:4],1),np.concatenate(tiles[4:8],1)],0))
