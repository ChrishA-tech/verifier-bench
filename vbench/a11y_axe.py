"""Run axe-core (the industry accessibility engine) on a generated report in headless Chrome.

    npm i axe-core            # once, in this folder
    python -m vbench.a11y_axe report.html

Requires `pip install playwright` and a Chrome/Chromium install."""

import json
import pathlib
import shutil
import sys


def run_axe(path, axe_js="node_modules/axe-core/axe.min.js"):
    from playwright.sync_api import sync_playwright

    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=chrome) if chrome else p.chromium.launch()
        pg = b.new_page(viewport={"width": 1000, "height": 800})
        pg.goto(pathlib.Path(path).resolve().as_uri())
        pg.add_script_tag(content=pathlib.Path(axe_js).read_text())
        res = pg.evaluate(
            "axe.run(document, {runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa','best-practice']}})"
        )
        # also check 320px reflow
        pg.set_viewport_size({"width": 320, "height": 800})
        overflow = pg.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth")
        b.close()
    return {
        "violations": [{"id": v["id"], "impact": v["impact"], "nodes": len(v["nodes"])} for v in res["violations"]],
        "passes": len(res["passes"]),
        "incomplete": len(res["incomplete"]),
        "horizontal_scroll_at_320px": overflow,
    }


if __name__ == "__main__":
    r = run_axe(sys.argv[1], *(sys.argv[2:3]))
    print(json.dumps(r, indent=1))
    sys.exit(1 if r["violations"] else 0)
