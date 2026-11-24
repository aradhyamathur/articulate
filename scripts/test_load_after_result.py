import sys, time
sys.path.insert(0, '.')
from articulate.ui import App
from playwright.sync_api import sync_playwright
S = sys.argv[1]
app = App(port=8095, out='out/sunblade', data_dirs=['data'])
time.sleep(2)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--use-gl=swiftshader', '--enable-unsafe-swiftshader'])
    pg = b.new_page(viewport={'width': 1500, 'height': 900})
    pg.goto('http://localhost:8095'); time.sleep(8)
    app._bg(app.load_mesh, 'data/mecha.stl')
    time.sleep(3); pg.screenshot(path=f'{S}/load_during.png')
    t = time.time()
    while app.busy and time.time() - t < 300: time.sleep(1)
    print('load took', round(time.time() - t + 3), 's; status:', app.status.content)
    time.sleep(6); pg.screenshot(path=f'{S}/load_after.png')
    print('rig cleared:', app.rig is None, 'input visible:', app.part_nodes['/input'].visible,
          'parts left:', [k for k in app.part_nodes if k.startswith('/parts')])
    b.close()
