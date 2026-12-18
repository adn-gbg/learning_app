"""Search, project ticks and notes in a real browser."""

import pytest
from playwright.sync_api import expect

pytestmark = pytest.mark.browser


def test_slash_focuses_search_and_typing_finds_a_card_by_lesson_code(live_server, page):
    page.goto(f"{live_server}/card/E-09")
    page.keyboard.press("/")  # focus goes to the search box in the top bar
    expect(page.locator("#top-search")).to_be_focused()
    page.keyboard.type("05.03")  # while typing, shortcut keys must not fire
    page.keyboard.press("Enter")
    page.wait_for_url("**/search?q=05.03")
    expect(page.locator(".results")).to_contain_text("Covers AI Engineering 05.03")
    page.get_by_role("link", name="Trace the shapes").first.click()
    page.wait_for_url("**/card/E-11")


def test_ticking_a_project_task_is_saved(live_server, page):
    page.goto(f"{live_server}/projects")
    first_box = page.locator("[data-task-id]").first
    with page.expect_response("**/api/task"):
        first_box.check()
    expect(page.locator(".done-count").first).to_have_text("1")
    page.reload()
    expect(page.locator("[data-task-id]").first).to_be_checked()
    expect(page.locator(".done-count").first).to_have_text("1")


def test_a_note_saves_as_you_type_and_comes_back(live_server, page):
    page.goto(f"{live_server}/card/E-09")
    page.get_by_text("My note").click()
    box = page.locator("#note-text")
    with page.expect_response("**/api/note"):
        box.fill("badge = key")
    expect(page.locator(".note-status")).to_have_text("Saved.")
    page.reload()
    expect(page.locator("#note-text")).to_have_value("badge = key")


def test_typing_g_or_r_in_a_note_does_not_rate_the_card(live_server, page):
    page.goto(f"{live_server}/card/E-09")
    page.locator(".answer > summary").click()
    page.get_by_text("My note").click()
    page.locator("#note-text").click()
    page.keyboard.type("grgr and / and space")
    expect(page.locator('[data-rating="known"]')).to_have_attribute("aria-pressed", "false")
    expect(page.locator('[data-rating="review"]')).to_have_attribute("aria-pressed", "false")
    assert page.url.endswith("/card/E-09")


def test_new_pages_fit_360_px(live_server, page):
    page.set_viewport_size({"width": 360, "height": 740})
    for path in ["/projects", "/search?q=attention", "/glossary", "/review"]:
        page.goto(live_server + path)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), path
