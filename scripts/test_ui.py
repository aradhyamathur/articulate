"""Headless UI test: open result, pose joints, simulate manual annotation clicks."""
import sys, time, json, threading, types, numpy as np
sys.path.insert(0, '.')
from articulate.ui import App
from playwright.sync_api import sync_playwright
mesh, out, shots = sys.argv[1], sys.argv[2], sys.argv[3]
app = App(port=8093, mesh=mesh, out=out, data_dirs=['data'])
time.sleep(2)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--use-gl=swiftshader', '--enable-unsafe-swiftshader'])
    pg = b.new_page(viewport={'width': 1500, 'height': 900})
    pg.goto('http://localhost:8093'); time.sleep(8)
    pg.screenshot(path=f'{shots}/ui_rest.png')
    # pose: raise right arm, bend knees, turn head
    for (jn, d), v in {('r_shoulder', 'tilt_a'): -10, ('l_knee', 'flex'): -60, ('r_knee', 'flex'): 30, ('neck', 'twist'): 60,
                       ('l_elbow', 'flex'): 45, ('waist', 'twist'): 40}.items():
        if (jn, d) in app.sliders: app.sliders[(jn, d)].value = v
    app.explode.value = 0.0; app._pose(); time.sleep(3)
    pg.screenshot(path=f'{shots}/ui_posed.png')
    app.explode.value = 1.5; app._pose(); time.sleep(3)
    pg.screenshot(path=f'{shots}/ui_exploded.png')
    # ---- manual annotation: replay clicks along rays through known landmarks
    ref = {k: np.array(v) for k, v in json.load(open(out + '/joints.json'))['landmarks'].items()}
    app.start_annotation(True); time.sleep(1)
    fwd = np.array(json.load(open(out + '/rig.json'))['frame']['forward'])
    errs = {}
    while app._missing():
        name = app.ann_name.value
        o = ref[name] + fwd * 100.0
        ev = types.SimpleNamespace(ray_origin=tuple(o), ray_direction=tuple(-fwd))
        app._on_scene_click(ev)
        placed = app.job.L.get(name)
        errs[name] = None if placed is None else float(np.linalg.norm(placed - ref[name]))
        if placed is None:
            app.job.L[name] = ref[name]  # missed the mesh: emulate gizmo fix
            app._next_missing()
    app.finish_annotation(); time.sleep(2)
    pg.screenshot(path=f'{shots}/ui_annot.png')
    print('annotation placement error (mm):', {k: (round(v, 2) if v is not None else 'miss') for k, v in errs.items()})
    print('status:', app.status.content)
    b.close()
