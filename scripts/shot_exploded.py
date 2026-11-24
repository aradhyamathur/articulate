import sys, time
sys.path.insert(0, '.')
from articulate.ui import App
from playwright.sync_api import sync_playwright
app = App(port=8094, out=sys.argv[1], data_dirs=['data'])
time.sleep(2)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--use-gl=swiftshader', '--enable-unsafe-swiftshader'])
    pg = b.new_page(viewport={'width': 1600, 'height': 1000})
    pg.goto('http://localhost:8094'); time.sleep(8)
    app.explode.value = 1.2; app._pose(); time.sleep(4)
    pg.screenshot(path=sys.argv[2])
    b.close()
