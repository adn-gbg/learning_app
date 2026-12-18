"""Checks that need a real browser: layout, keyboard, saved settings."""

import pytest

pytestmark = pytest.mark.browser


def test_no_card_page_scrolls_sideways_at_360_px(live_server, page, content):
    page.set_viewport_size({"width": 360, "height": 740})
    too_wide = []
    for card in content.cards:
        page.goto(f"{live_server}/card/{card['id']}")
        overflow = page.evaluate(
            "document.documentElement.scrollWidth - document.documentElement.clientWidth"
        )
        if overflow > 0:
            too_wide.append((card["id"], overflow))
    assert too_wide == []


def test_other_pages_do_not_scroll_sideways_at_360_px(live_server, page):
    page.set_viewport_size({"width": 360, "height": 740})
    for path in ["/", "/path", "/course/math", "/course/systems"]:
        page.goto(live_server + path)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), path


def test_arrow_keys_move_between_cards(live_server, page):
    page.goto(f"{live_server}/card/E-02")
    page.keyboard.press("ArrowRight")
    page.wait_for_url("**/card/E-03")
    page.keyboard.press("ArrowLeft")
    page.wait_for_url("**/card/E-02")


def test_theme_choice_is_applied_and_survives_a_reload(live_server, page):
    page.goto(f"{live_server}/")
    page.locator(".settings > summary").click()
    with page.expect_response("**/api/setting"):
        page.get_by_label("Dark", exact=True).check()
    assert page.evaluate("document.documentElement.dataset.theme") == "dark"
    page.reload()
    assert page.evaluate("document.documentElement.dataset.theme") == "dark"


def test_dark_theme_colours_differ_from_light(live_server, page):
    page.goto(f"{live_server}/card/E-09")
    page.emulate_media(color_scheme="light")
    light = page.evaluate("getComputedStyle(document.body).backgroundColor")
    page.emulate_media(color_scheme="dark")
    dark = page.evaluate("getComputedStyle(document.body).backgroundColor")
    assert light != dark


def test_show_answer_reveals_the_answer(live_server, page):
    page.goto(f"{live_server}/card/E-09")
    answer = page.locator(".check-answer")
    assert not answer.is_visible()
    page.locator(".answer > summary").click()
    assert answer.is_visible() and "4" in answer.inner_text()
