"""Small static accessibility checks (a subset of WCAG 2.2 A/AA) plus contrast maths.
Not a replacement for an axe/Lighthouse run or manual screen-reader testing (see a11y_axe.py)."""

import re
import sys
from html.parser import HTMLParser


def lum(hexcol):
    h = hexcol.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    r, g, b = (int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def contrast(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


class P(HTMLParser):
    def __init__(self):
        super().__init__()
        self.issues = []
        self.h = []
        self.tags = []
        self.title = ""
        self.in_title = False
        self.lang = None
        self.tables = []
        self.landmarks = set()
        self.cur = None
        self.links = []
        self.cur_link = None

    def handle_starttag(self, tag, a):
        a = dict(a)
        self.tags.append(tag)
        if tag == "html":
            self.lang = a.get("lang")
        if tag == "title":
            self.in_title = True
        if re.fullmatch(r"h[1-6]", tag):
            self.h.append(int(tag[1]))
        if tag in ("main", "header", "footer", "nav"):
            self.landmarks.add(tag)
        if tag == "img" and "alt" not in a:
            self.issues.append("img without alt")
        if tag == "table":
            self.cur = {"caption": False, "th": 0, "th_scope": 0}
            self.tables.append(self.cur)
        if tag == "caption" and self.cur:
            self.cur["caption"] = True
        if tag == "th" and self.cur:
            self.cur["th"] += 1
            self.cur["th_scope"] += "scope" in a
        if tag == "a":
            self.cur_link = {"href": a.get("href"), "text": ""}
            self.links.append(self.cur_link)
        if tag in ("input", "select", "textarea") and not (a.get("aria-label") or a.get("id")):
            self.issues.append(f"<{tag}> without label")

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        if tag == "table":
            self.cur = None
        if tag == "a":
            self.cur_link = None

    def handle_data(self, d):
        if self.in_title:
            self.title += d
        if self.cur_link is not None:
            self.cur_link["text"] += d


def check(html_text):
    p = P()
    p.feed(html_text)
    out = list(p.issues)
    if not p.lang:
        out.append("missing <html lang>")
    if not p.title.strip():
        out.append("missing <title>")
    if p.h.count(1) != 1:
        out.append(f"expected exactly one h1, found {p.h.count(1)}")
    for prev, nxt in zip(p.h, p.h[1:]):
        if nxt > prev + 1:
            out.append(f"heading level skipped: h{prev} -> h{nxt}")
    if "main" not in p.landmarks:
        out.append("no <main> landmark")
    if not re.search(r'class="skip"[^>]*href="#', html_text) and 'href="#main"' not in html_text:
        out.append("no skip link")
    for t in p.tables:
        if not t["caption"]:
            out.append("table without <caption>")
        if t["th"] and t["th_scope"] < t["th"]:
            out.append("table header cells without scope")
    for l in p.links:
        if not l["text"].strip():
            out.append(f"link with no text: {l['href']}")
    css = dict(re.findall(r"--(\w+):(#[0-9a-fA-F]{3,6})", html_text))
    pairs = [("fg", "bg"), ("muted", "bg"), ("ok", "bg"), ("bad", "bg"), ("link", "bg")]
    for fg, bg in pairs:
        if fg in css and bg in css and contrast(css[fg], css[bg]) < 4.5:
            out.append(f"low contrast {fg} on {bg}: {contrast(css[fg], css[bg]):.2f}")
    return out


if __name__ == "__main__":
    issues = check(open(sys.argv[1]).read())
    print("\n".join(issues) or "no issues found by static checks")
    sys.exit(1 if issues else 0)
