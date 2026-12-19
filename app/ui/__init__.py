"""Static interface assets: stylesheet (with the Inter fonts embedded), browser renderer and page templates.

The fonts are embedded as base64 ``@font-face`` sources so that the interface never requests an external resource.
Inter is distributed under the SIL Open Font License 1.1 (``app/assets/fonts/OFL.txt``).
"""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path

UI_DIR = Path(__file__).resolve().parent
FONTS_DIR = UI_DIR.parent / "assets" / "fonts"
PAGES = {"overview": "/", "analysis": "/analysis", "federated": "/federated", "trust": "/trust", "edge": "/edge"}
TITLES = {"overview": "Overview", "analysis": "Image analysis", "federated": "Federated learning",
          "trust": "Trust & robustness", "edge": "Edge AI"}


def _font_face(file: str, weight: int) -> str:
    data = base64.b64encode((FONTS_DIR / file).read_bytes()).decode("ascii")
    return (f"@font-face{{font-family:MTInter;font-weight:{weight};font-style:normal;font-display:block;"
            f"src:url(data:font/woff;base64,{data}) format('woff')}}")


@lru_cache(maxsize=1)
def stylesheet() -> str:
    return "\n".join([_font_face("Inter-Regular.woff", 400), _font_face("Inter-Bold.woff", 700),
                      (UI_DIR / "styles.css").read_text(encoding="utf-8")])


@lru_cache(maxsize=1)
def renderer() -> str:
    return (UI_DIR / "app.js").read_text(encoding="utf-8")


def page_template(page: str) -> str:
    if page not in PAGES:
        raise ValueError(page)
    return f'<div id="mt" data-page="{page}"></div>'
