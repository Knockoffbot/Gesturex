"""End-to-end check: serves the app, opens it in Chromium with a fake webcam and verifies
that the browser network matches Python, the digit rules match, the calculator is correct,
and the hand tracker runs.   pip install playwright && playwright install chromium
    python tests/test_app.py
"""
import json, os, sys, threading, functools, http.server
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
from train_models import forward, perturb, load                       # noqa: E402
from playwright.sync_api import sync_playwright                     # noqa: E402

class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8765), functools.partial(Quiet, directory=ROOT))
threading.Thread(target=srv.serve_forever, daemon=True).start()

model = json.load(open(os.path.join(ROOT, "models", "letters_model.json")))
X, y = load([os.path.join(ROOT, "data", "asl-kaggle.json")], "samples", 126)
X = X[:, :63]
Xp = perturb(X, rot=25, noise=.015, rng=np.random.default_rng(7))      # variety of inputs for the parity check
Xall = np.vstack([X, Xp])
py = forward(model, Xall)
fails = []
def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok: fails.append(name)

with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"])
    pg = b.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=1)
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" and "face_landmarker" not in m.text and "storage.googleapis" not in m.text and "Failed to load resource" not in m.text else None)
    pg.goto("http://127.0.0.1:8765/index.html")
    pg.wait_for_function("window.ASL && window.ASL.LM")
    pg.evaluate("ASL.ready")
    check("letter network loads", "Letter network loaded" in pg.inner_text("#status"), pg.inner_text("#status"))

    js = np.array(pg.evaluate("vs => vs.map(v => { const p = ASL.mlp(v); return ASL.LM.labels.map(l => p[l]); })", Xall.tolist()))
    check("browser network == Python network", np.abs(js - py).max() < 1e-6 and (js.argmax(1) == py.argmax(1)).all(),
          f"max prob diff {np.abs(js - py).max():.2e}, {len(Xall)} inputs")

    exp = {"O": "0", "D": "1", "V": "2", "W": "6", "F": "9", "B": "4"}
    digits = pg.evaluate("vs => vs.map(v => ASL.numberRule(v))", X.tolist())
    hit = sum(d == exp[l] for d, l in zip(digits, y) if l in exp); tot = sum(l in exp for l in y)
    check("digit rules on digit-shaped letters >= 90%", hit / tot >= .9, f"{hit}/{tot}")

    cases = {"3-5": -2, "-2+3": 1, "2+3*4": 14, "1.5*2": 3, "10/4": 2.5, "7--2": 9, "6/0": "err", "5+": "err", "1.2.3+1": "err"}
    got = pg.evaluate("cs => cs.map(c => ASL.compute(c))", list(cases))
    ok = all(("error" in g) if v == "err" else g.get("value") == v for g, v in zip(got, cases.values()))
    check("calculator", ok, json.dumps(dict(zip(cases, got))))

    pg.click("#start")
    pg.wait_for_function("document.querySelector('#fps').textContent.includes('fps')", timeout=60000)
    check("camera + hand tracker running", True, pg.inner_text("#fps") + "; " + pg.inner_text("#status"))
    pg.screenshot(path=os.path.join(ROOT, "tests", "screen_translate.png"))
    pg.click("[data-mode=numbers]"); pg.click("[data-tab=md]"); pg.click("#verify")
    pg.wait_for_function("document.querySelector('#vout').textContent.includes('Network in this browser')", timeout=60000)
    print("     model tab:", pg.inner_text("#vout"))
    pg.screenshot(path=os.path.join(ROOT, "tests", "screen_model.png"), full_page=True)
    pg.click("[data-tab=ln]"); pg.screenshot(path=os.path.join(ROOT, "tests", "screen_learn.png"))
    pg.click("[data-tab=qz]"); pg.click("text=Fingerspelling"); pg.screenshot(path=os.path.join(ROOT, "tests", "screen_quiz.png"))
    pg.set_viewport_size({"width": 390, "height": 844}); pg.click("[data-tab=tr]")
    check("no horizontal scroll on phone width", pg.evaluate("document.documentElement.scrollWidth <= 390"))
    check("no JavaScript errors", not errors, "; ".join(errors[:3]))
    b.close()
srv.shutdown()
print("\nALL PASSED" if not fails else f"\n{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
