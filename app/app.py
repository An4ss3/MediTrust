"""MediTrust · local Gradio application (phase 7.0 / 7.1 prototype).

Run from the repository root, with the application environment:

    .venv-app\\Scripts\\python.exe -m app            (or: python app/app.py)

The server listens on 127.0.0.1 only, with ``share=False``, Gradio telemetry disabled and a dedicated temporary
folder. The interface is a custom HTML/CSS/JS shell (H&E Paper identity, decision D7-1) rendered by ``gr.HTML``; the
browser calls the Python functions of ``app/api.py`` through Gradio's server functions. Each space has its own route.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):                       # allow "python app/app.py"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import AppConfig                    # noqa: E402
from app.privacy import configure_environment, configure_logging, log_event  # noqa: E402

CONFIG = AppConfig()
configure_environment(CONFIG.temp_dir)              # before importing Gradio (telemetry, temporary folder)

import gradio as gr                                 # noqa: E402

from app import __version__                         # noqa: E402
from app.api import SERVER_FUNCTIONS, services      # noqa: E402
from app.ui import PAGES, TITLES, page_template, renderer, stylesheet  # noqa: E402


def _page(page: str) -> None:
    gr.HTML(value="", html_template=page_template(page), js_on_load=renderer(), server_functions=SERVER_FUNCTIONS,
            apply_default_css=False, container=False, padding=False, elem_id=f"mt-page-{page}")


def build() -> gr.Blocks:
    with gr.Blocks(title="MediTrust", analytics_enabled=False, fill_width=True,
                   delete_cache=(CONFIG.cache_check_seconds, CONFIG.cache_max_age_seconds)) as demo:
        _page("overview")
    for page, path in PAGES.items():
        if page == "overview":
            continue
        with demo.route(TITLES[page], path):
            _page(page)
    return demo


def theme() -> gr.themes.Base:
    # System font names only: a GoogleFont here would make the browser contact fonts.googleapis.com.
    return gr.themes.Base(font=["MTInter", "Arial", "sans-serif"], font_mono=["Consolas", "monospace"])


def prepare(warm: bool = True) -> None:
    """Verify every artefact against the frozen register, open the ONNX sessions and load the examples."""
    s = services()
    rows = s.registry.report()
    fatal = False
    for r in rows:
        if r["status"] != "ok":
            needed = r["name"].endswith(".onnx")          # the ONNX files are required; the others degrade one feature
            fatal |= needed
            print(f"[MediTrust] {'ERROR' if needed else 'warning'}: {r['message']}", file=sys.stderr)
    if fatal:
        raise SystemExit(2)
    try:
        n = len(s.examples)                               # checks the example manifest and the PNG hashes
    except Exception as e:  # noqa: BLE001
        print(f"[MediTrust] ERROR: {getattr(e, 'user_message', e)}", file=sys.stderr)
        raise SystemExit(2) from None
    if warm:
        s.inference.warm_up()
    log_event("ready", artifacts_ok=sum(r["status"] == "ok" for r in rows), artifacts=len(rows), examples=n)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="MediTrust local application")
    ap.add_argument("--port", type=int, default=CONFIG.port)
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--inbrowser", action="store_true", help="open the default browser")
    args = ap.parse_args(argv)
    configure_logging()
    prepare(warm=not args.no_warmup)
    print(f"MediTrust {__version__} · http://{CONFIG.host}:{args.port} · local only · research use, not for clinical use")
    build().launch(server_name=CONFIG.host, server_port=args.port, share=False, ssr_mode=False, footer_links=[],
                   max_file_size=CONFIG.max_file_size, css=stylesheet(), theme=theme(), inbrowser=args.inbrowser,
                   show_error=False, enable_monitoring=False)


if __name__ == "__main__":
    main()
