from pathlib import Path

import pytest

from app.content import Content, load_content

CONTENT_DIR = Path(__file__).resolve().parent.parent / "content"


@pytest.fixture(scope="session")
def content_text():
    return (CONTENT_DIR / "learning_content.md").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def fraud_text():
    return (CONTENT_DIR / "fraud_content.md").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def content(content_text):
    """The AI track."""
    return Content(content_text, "ai")


@pytest.fixture(scope="session")
def fraud_content(fraud_text):
    return Content(fraud_text, "fraud")


@pytest.fixture(scope="session")
def all_content():
    return load_content(CONTENT_DIR)


# ---- real browser support (tests marked "browser") ----

import threading  # noqa: E402

from werkzeug.serving import make_server  # noqa: E402

from app import create_app  # noqa: E402


@pytest.fixture()
def live_server(tmp_path):
    """The app on a free local port with its own empty database."""
    app = create_app({"DATABASE": tmp_path / "browser-test.db", "TESTING": True})
    server = make_server("127.0.0.1", 0, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture(scope="session")
def browser():
    """An installed Edge or Chrome, else Playwright's own Chromium. Skips if none starts."""
    playwright_module = pytest.importorskip("playwright.sync_api")
    with playwright_module.sync_playwright() as playwright:
        for channel in ("msedge", "chrome", None):
            try:
                launched = (
                    playwright.chromium.launch(channel=channel)
                    if channel
                    else (playwright.chromium.launch())
                )
            except Exception:
                continue
            yield launched
            launched.close()
            return
    pytest.skip("No browser could be started for Playwright")


@pytest.fixture()
def page(browser):
    context = browser.new_context(viewport={"width": 1000, "height": 800})
    page = context.new_page()
    yield page
    context.close()


@pytest.fixture(scope="session")
def client_with_views(tmp_path_factory):
    """A real app, to look at the annotated HTML kept for every card."""
    return create_app({"DATABASE": tmp_path_factory.mktemp("views") / "views.db", "TESTING": True})
