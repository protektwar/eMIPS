#!/usr/bin/env python3
"""Create or update the GUI translation file for a language.

    python3 tools/extract_gui_strings.py ro   # -> emips/gui/translations/emips_ro.ts

Collects every ``tr("...")`` / ``N_("...")`` literal in ``emips/gui/*.py``, and the web
page's strings (``_("...")`` / ``N_("...")`` in ``web/app.js``, the texts, titles,
placeholders and aria-labels of ``web/index.html``), and writes a Qt Linguist ``.ts``
file (context ``eMIPS``) that both the window and the page read.  Existing translations are kept;
strings no longer used are marked ``vanished``; new ones are ``unfinished``.
Edit the result with Qt Linguist or a text editor — the GUI reads ``.ts``
directly (see ``emips/gui/i18n.py``).
"""

from __future__ import annotations

import ast
import re
import sys
from html.parser import HTMLParser
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUI = ROOT / "emips" / "gui"
WEB = ROOT / "web"


def collect() -> dict[str, list[tuple[str, int]]]:
    """``{string: [(file, line), ...]}`` in source order."""
    found: dict[str, list[tuple[str, int]]] = {}
    for path in sorted(GUI.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in ("tr", "N_") and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)):
                found.setdefault(node.args[0].value, []).append(
                    (path.relative_to(ROOT).as_posix(), node.lineno))
    for text, f, line in collect_web():
        found.setdefault(text, []).append((f, line))
    return found


# a JavaScript string literal (double or single quotes), and _( / N_( calls of literals
# joined by + (the page writes long ones over several lines)
_JS_STR = r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\''
_JS_CALL = re.compile(r"\b(?:N_|_)\(\s*((?:" + _JS_STR + r")(?:\s*\+\s*(?:" + _JS_STR + r"))*)")


def _js_unquote(lit: str) -> str:
    body = lit[1:-1]
    return re.sub(r"\\(.)", lambda m: {"n": "\n", "t": "\t"}.get(m.group(1), m.group(1)), body)


def _norm(text: str) -> str:
    """As the page looks a text up: trimmed, every run of white space one space."""
    return " ".join(text.split())


class _Page(HTMLParser):
    """index.html's texts and title / placeholder / aria-label attributes (not in
    script, style, code, pre or textarea: what the page's translateDocument walks)."""

    SKIP = {"script", "style", "code", "pre", "textarea"}
    ATTRS = ("title", "placeholder", "aria-label")

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found: list[tuple[str, int]] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        for k, v in attrs:
            if k in self.ATTRS and v and re.search("[A-Za-z]", v):
                self.found.append((_norm(v), self.getpos()[0]))

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip and re.search("[A-Za-z]", data):
            self.found.append((_norm(data), self.getpos()[0]))


def collect_web() -> list[tuple[str, str, int]]:
    """``(string, file, line)`` of the web page's strings."""
    out = []
    js = WEB / "app.js"
    if js.is_file():
        text = js.read_text(encoding="utf-8")
        for m in _JS_CALL.finditer(text):
            parts = re.findall(_JS_STR, m.group(1))
            out.append(("".join(_js_unquote(p) for p in parts), "web/app.js",
                        text.count("\n", 0, m.start()) + 1))
    page = WEB / "index.html"
    if page.is_file():
        parser = _Page()
        parser.feed(page.read_text(encoding="utf-8"))
        out += [(t, "web/index.html", line) for t, line in parser.found]
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    code = argv[0]
    out = GUI / "translations" / f"emips_{code}.ts"
    old: dict[str, ET.Element] = {}
    if out.is_file():
        for msg in ET.parse(out).getroot().iter("message"):
            old[msg.findtext("source") or ""] = msg.find("translation")
    strings = collect()
    ts = ET.Element("TS", version="2.1", language=code)
    ctx = ET.SubElement(ts, "context")
    ET.SubElement(ctx, "name").text = "eMIPS"
    done = 0
    for src, locs in sorted(strings.items(), key=lambda kv: kv[1][0]):
        msg = ET.SubElement(ctx, "message")
        for f, line in locs:
            ET.SubElement(msg, "location", filename=f"../../../{f}", line=str(line))
        ET.SubElement(msg, "source").text = src
        prev = old.get(src)
        t = ET.SubElement(msg, "translation")
        if prev is not None and (prev.text or "").strip():
            t.text = prev.text
            done += 1
            if prev.get("type") == "unfinished":
                t.set("type", "unfinished")
        else:
            t.set("type", "unfinished")
    for src, prev in old.items():
        if src not in strings and prev is not None and (prev.text or "").strip():
            msg = ET.SubElement(ctx, "message")
            ET.SubElement(msg, "source").text = src
            t = ET.SubElement(msg, "translation", type="vanished")
            t.text = prev.text
    ET.indent(ts)
    out.parent.mkdir(exist_ok=True)
    out.write_text('<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE TS>\n'
                   + ET.tostring(ts, encoding="unicode") + "\n", encoding="utf-8")
    print(f"{out.relative_to(ROOT)}: {len(strings)} strings, {done} translated")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
