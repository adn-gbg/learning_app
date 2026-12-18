"""Focus mode, the font choice and the no-network promise, in a real browser."""

import pytest
from playwright.sync_api import expect

pytestmark = pytest.mark.browser


def test_f_toggles_focus_mode_hides_the_menu_and_is_remembered(page, live_server):
    page.goto(f"{live_server}/card/E-09")
    expect(page.locator(".site-header")).to_be_visible()
    page.keyboard.press("f")
    expect(page.locator(".site-header")).to_be_hidden()
    expect(page.get_by_role("button", name="Leave focus mode (f)")).to_be_visible()
    page.reload()
    expect(page.locator(".site-header")).to_be_hidden()
    page.get_by_role("button", name="Leave focus mode (f)").click()
    expect(page.locator(".site-header")).to_be_visible()
    page.reload()
    expect(page.locator(".site-header")).to_be_visible()


def test_typing_f_in_a_note_does_not_toggle_focus_mode(page, live_server):
    page.goto(f"{live_server}/card/E-09")
    page.get_by_text("My note").click()
    page.locator("#note-text").type("focus")
    expect(page.locator(".site-header")).to_be_visible()


def test_the_timer_is_off_until_started_and_can_be_stopped(page, live_server):
    page.goto(f"{live_server}/card/E-09")
    page.keyboard.press("f")
    expect(page.locator("#focus-timer")).to_have_text("")
    page.get_by_role("button", name="Start 25 minute timer").click()
    expect(page.locator("#focus-timer")).to_contain_text("left")
    page.get_by_role("button", name="Stop timer").click()
    expect(page.locator("#focus-timer")).to_have_text("")


def test_easier_to_read_font_is_chosen_remembered_and_loaded(page, live_server):
    page.goto(f"{live_server}/card/E-09")
    page.locator(".settings > summary").click()
    page.get_by_label("Easier to read").check()
    page.reload()
    family = page.evaluate("getComputedStyle(document.body).fontFamily")
    assert family.startswith('"Atkinson Hyperlegible"')
    page.wait_for_function("document.fonts.check('16px \"Atkinson Hyperlegible\"')")


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/path",
        "/review",
        "/projects",
        "/glossary",
        "/search?q=cache",
        "/course/engineering",
        "/card/E-09",
        "/card/M-09",
    ],
)
def test_pages_never_ask_for_anything_outside_this_app(page, live_server, path):
    outside = []
    page.on(
        "request",
        lambda request: not request.url.startswith(live_server) and outside.append(request.url),
    )
    page.goto(f"{live_server}{path}")
    if path == "/card/M-09":
        page.get_by_role("button", name="Try it").click()
        expect(page.locator("#widget-root .widget-readout")).not_to_be_empty()
    page.wait_for_load_state("networkidle")
    assert outside == []
