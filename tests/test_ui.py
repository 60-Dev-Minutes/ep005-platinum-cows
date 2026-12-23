"""The replay page in a real browser: seek, timeline sync, missing data, reveal, keyboard scorecard, and numbers equal to the exported files."""
import json, re, threading
import pytest
from cowcam import demo
from cowcam.common import DATA, REPORTS, RUNS, SYNTHETIC

pw = pytest.importorskip("playwright.sync_api")
N = ["No answer", "Walking", "Standing", "Feeding, head up", "Feeding, head down", "Licking", "Drinking", "Lying"]


@pytest.fixture(scope="module")
def page():
    if SYNTHETIC or not (REPORTS / "metrics.json").exists() or "C_camera" not in json.loads((REPORTS / "metrics.json").read_text()): pytest.skip("needs a scored run")
    if not (DATA / "raw/visual_data").exists() or not (RUNS / "oof/budget1080").exists(): pytest.skip("needs the dataset's labels and this machine's predictions")
    demo.export(); s = demo.serve(0, False); threading.Thread(target=s.serve_forever, daemon=True).start()
    with pw.sync_playwright() as p:
        try: b = p.chromium.launch(channel="chrome")
        except Exception: pytest.skip("no Chrome")
        g = b.new_page(viewport=dict(width=1920, height=1080)); g.errors = []; g.on("pageerror", lambda e: g.errors.append(str(e))); g.root = f"http://127.0.0.1:{s.server_address[1]}/"; g.goto(g.root); g.wait_for_function("window.ready"); yield g; b.close(); s.shutdown()


@pytest.fixture(scope="module")
def data(page): return json.loads((demo.OUT / "data.json").read_text())


def go(g, t, cow): g.goto(g.root + f"?t={t}&cow={cow}"); g.wait_for_function("window.ready"); g.wait_for_timeout(150)


def test_seek_shows_the_exported_answer(page, data):
    for i in range(37, len(data["t"]), 977):
        for c in (0, 9, 15):
            go(page, data["t"][i], data["cows"][c]); p, s = data["cam"][c][i], data["src"][c][i]
            assert data["local"][i] in page.inner_text("#stamp"); say = page.inner_text("#fsay"); assert (N[p] in say) if s else ("Lost" in say)
            assert ("Camera sees" in say) == (s == 1); page.keyboard.press("r"); assert (N[data["truth"][c][i]] if data["truth"][c][i] else "out of the pen") in page.inner_text("#fref")


def test_arrow_keys_step_exactly_one_frame(page, data):
    go(page, data["t"][500], 3); page.keyboard.press("ArrowRight"); assert data["local"][501] in page.inner_text("#stamp"); assert page.get_attribute("#lines", "aria-valuetext") == data["local"][501]; page.keyboard.press("ArrowLeft"); assert data["local"][500] in page.inner_text("#stamp")


def test_missing_and_inferred_are_labelled(page, data):
    lost = next(((c, i) for c in range(16) for i in range(len(data["t"])) if data["src"][c][i] == 0), None); inf = next((c, i) for c in range(16) for i in range(200, len(data["t"])) if data["src"][c][i] == 2)
    if lost: go(page, data["t"][lost[1]], data["cows"][lost[0]]); assert "Lost" in page.inner_text("#fsay")
    go(page, data["t"][inf[1]], data["cows"][inf[0]]); assert "Inferred" in page.inner_text("#fsay") and "Not identified in this frame" in page.inner_text("#fsay")


def test_truth_is_hidden_until_revealed(page, data):
    go(page, data["t"][800], 2); assert "Guess" in page.inner_text("#fref"); page.keyboard.press("r"); assert "Human label" in page.inner_text("#fref"); page.keyboard.press("n"); assert "Guess" in page.inner_text("#fref")


def test_scorecard_opens_by_keyboard_and_matches_metrics(page):
    m = json.loads((REPORTS / "metrics.json").read_text()); page.goto(page.root); page.wait_for_function("window.ready"); page.keyboard.press("s"); t = page.inner_text("#dlg")
    for v in (m["B_all16"]["macro_f1"], m["C_camera"]["macro_f1"], m["C_sensor"]["macro_f1"], m["bootstrap"]["30"]["delta_ci"][0], m["bootstrap"]["30"]["delta_ci"][1]): assert f"{v:.3f}" in t
    rows = page.locator("#dlg tbody tr"); assert rows.count() == 7
    for k, c in enumerate(m["C_camera"]["class_f1"]): r = rows.nth(k).inner_text(); assert f"{m['C_camera']['class_f1'][c]:.3f}" in r and f"{m['C_sensor']['class_f1'][c]:.3f}" in r and f"{m['C_camera']['support'][c]:,}" in r
    assert m["verdict"]["tier"] in t; page.keyboard.press("Escape"); assert not page.evaluate("document.getElementById('dlg').open")


def test_simulation_is_labelled_and_only_one_camera_is_served(page):
    assert "SIMULATED" in page.inner_text("#banner") and "not live" in page.inner_text("#banner"); import urllib.request, urllib.error
    for u in ("frame/cam_2/1690271846.jpg", "../data/truth_grid.parquet", "metrics.json"):
        with pytest.raises(urllib.error.HTTPError): urllib.request.urlopen(page.root + u, timeout=5)


def test_report_numbers_match_metrics():
    if not (REPORTS / "VERDICT.md").exists(): pytest.skip("no report")
    m = json.loads((REPORTS / "metrics.json").read_text()); v = (REPORTS / "VERDICT.md").read_text()
    if "C_camera" not in m: pytest.skip("no score")
    for x in (m["B_all16"]["macro_f1"], m["C_camera"]["macro_f1"], m["C_sensor"]["macro_f1"], m["delta"]): assert re.search(re.escape(f"{abs(x):.4f}"), v)
    assert f"Tier: {m['verdict']['tier']}" in v


def test_no_page_errors(page): assert page.errors == []
