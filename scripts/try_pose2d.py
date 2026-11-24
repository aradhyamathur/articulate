import sys, numpy as np, trimesh, cv2
sys.path.insert(0,'.')
from articulate.render import Renderer, sphere_views
from rtmlib import BodyWithFeet, draw_skeleton
m=trimesh.load('data/sunblade.stl')
c=m.bounds.mean(0); r=np.linalg.norm(m.extents)/2
R=Renderer(m,512)
views=sphere_views(c,r,[0,0,1],n_az=8,elevations=(0,30))
model=BodyWithFeet(mode='balanced',backend='onnxruntime',device='cpu')
tiles=[]
for v in views:
    img=R.render(v)[..., ::-1].copy()
    kps,sc=model(img)
    print(len(kps), None if len(kps)==0 else np.round(sc[0].mean(),2))
    tiles.append(draw_skeleton(img.copy(),kps,sc,openpose_skeleton=False,kpt_thr=0.3))
rows=[np.concatenate(tiles[i:i+8],1) for i in range(0,len(tiles),8)]
cv2.imwrite(sys.argv[1],np.concatenate(rows,0))
