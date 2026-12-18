"""The self-check in a real browser, including its keyboard shortcuts."""

import pytest
from playwright.sync_api import expect

pytestmark = pytest.mark.browser


def expect_pressed(page, rating, value="true"):
    expect(page.locator(f'[data-rating="{rating}"]')).to_have_attribute("aria-pressed", value)


def test_show_answer_then_got_it_is_saved_and_survives_a_reload(live_server, page):
    page.goto(f"{live_server}/card/E-09")
    page.locator(".answer > summary").click()
    with page.expect_response("**/api/progress"):
        page.get_by_role("button", name="Got it").click()
    expect_pressed(page, "known")
    expect(page.locator(".rating-note")).to_contain_text("Saved")
    page.reload()
    page.locator(".answer > summary").click()
    expect_pressed(page, "known")
    expect_pressed(page, "review", "false")


def test_review_again_says_when_the_card_comes_back(live_server, page):
    page.goto(f"{live_server}/card/E-09")
    page.locator(".answer > summary").click()
    with page.expect_response("**/api/progress"):
        page.get_by_role("button", name="Review again").click()
    expect(page.locator(".rating-note")).to_contain_text("Coming back on")


def test_opening_the_answer_marks_the_card_read(live_server, page):
    page.goto(f"{live_server}/card/E-09")
    with page.expect_response("**/api/progress"):
        page.locator(".answer > summary").click()
    page.goto(f"{live_server}/course/engineering")
    assert "Read" in page.locator("main li", has_text="E-09").inner_text()


def test_keys_space_g_and_r(live_server, page):
    page.goto(f"{live_server}/card/E-09")
    page.keyboard.press("g")  # ignored while the answer is hidden
    assert not page.locator(".check-answer").is_visible()
    page.keyboard.press("Space")
    assert page.locator(".check-answer").is_visible()
    with page.expect_response("**/api/progress"):
        page.keyboard.press("g")
    expect_pressed(page, "known")
    with page.expect_response("**/api/progress"):
        page.keyboard.press("r")
    expect_pressed(page, "review")


def test_continue_on_home_returns_to_the_card_you_left(live_server, page):
    page.goto(f"{live_server}/card/R-20?via=path")
    page.goto(f"{live_server}/")
    page.get_by_role("link", name="Continue").click()
    page.wait_for_url("**/card/R-20?via=path")
