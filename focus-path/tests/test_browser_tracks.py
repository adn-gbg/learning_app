"""The two tracks in a real browser: switch, fraud glossary, keyboard, narrow screens."""

import re
from urllib.parse import urlparse

import pytest
from card_html import short_pieces
from playwright.sync_api import expect

pytestmark = pytest.mark.browser

FRAUD_PAGES = ["/", "/path", "/course/fraud", "/projects", "/glossary", "/review", "/search?q=mule"]


def header_track(page):
    return page.locator(".track-switch a[aria-current=true]").inner_text()


def test_clicking_the_switch_changes_track_and_it_is_remembered(live_server, page):
    page.goto(f"{live_server}/")
    assert header_track(page) == "AI"
    page.locator(".track-switch").get_by_role("link", name="Fraud").click()
    expect(page.locator(".home")).to_contain_text("F-01")
    assert header_track(page) == "Fraud"
    page.reload()
    assert header_track(page) == "Fraud"
    page.locator(".track-switch").get_by_role("link", name="AI").click()
    expect(page.locator(".home")).to_contain_text("M-04")


def test_switching_back_returns_to_the_exact_card_of_each_track(live_server, page):
    page.goto(f"{live_server}/card/E-09?via=path")
    page.locator(".track-switch").get_by_role("link", name="Fraud").click()
    page.goto(f"{live_server}/card/F-06?via=path")
    page.locator(".track-switch").get_by_role("link", name="AI").click()
    page.get_by_role("link", name=re.compile("^Continue")).click()
    page.wait_for_url("**/card/E-09?via=path")
    page.locator(".track-switch").get_by_role("link", name="Fraud").click()
    page.get_by_role("link", name=re.compile("^Continue")).click()
    page.wait_for_url("**/card/F-06?via=path")


def press_tab_until(page, test_script, limit=40):
    for _ in range(limit):
        page.keyboard.press("Tab")
        if page.evaluate(test_script):
            return
    raise AssertionError(f"Tab never reached: {test_script}")


def test_keyboard_only_walk_from_home_through_one_fraud_card(live_server, page):
    page.goto(f"{live_server}/")
    # 1. reach the track switch and choose Fraud
    press_tab_until(page, "document.activeElement.textContent.trim() === 'Fraud'")
    page.keyboard.press("Enter")
    expect(page.locator(".track-switch a[aria-current=true]")).to_have_text("Fraud")
    # 2. the big button is the first thing after the header
    press_tab_until(page, "document.activeElement.classList.contains('button-primary')")
    page.keyboard.press("Enter")
    page.wait_for_url("**/card/F-01?via=path")
    # 3. a glossary term opens by keyboard focus, and Escape closes it
    press_tab_until(page, "document.activeElement.classList.contains('term')")
    expect(page.locator("#popover")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator("#popover")).to_be_hidden()
    # 4. show the answer with the space key, rate with g, go on with the right arrow
    page.locator("body").click(position={"x": 5, "y": 300})
    page.keyboard.press("Space")
    expect(page.locator(".check-answer")).to_be_visible()
    with page.expect_response("**/api/progress"):
        page.keyboard.press("g")
    expect(page.locator('[data-rating="known"]')).to_have_attribute("aria-pressed", "true")
    page.keyboard.press("ArrowRight")
    page.wait_for_url("**/card/F-02?via=path")


def test_the_fraud_popover_shows_the_fraud_definition(live_server, page):
    page.goto(f"{live_server}/track/fraud")
    page.goto(f"{live_server}/card/F-06")
    page.locator('.term[data-term="fraud:credential-stuffing"]:visible').hover()
    popover = page.locator("#popover")
    popover.wait_for(state="visible", timeout=1500)
    assert popover.locator(".popover-tag").inner_text() == "tech"
    assert "leaked passwords" in popover.locator(".popover-definition").inner_text()
    assert (
        popover.locator(".popover-link")
        .get_attribute("href")
        .endswith("#term-fraud:credential-stuffing")
    )


def test_a_word_in_both_glossaries_shows_each_tracks_own_definition(
    live_server, page, client_with_views
):
    def first_card_with(term_id):
        return next(
            card_id
            for card_id, views in client_with_views.card_views.items()
            if f'data-term="{term_id}"' in " ".join(short_pieces(views))
        )

    ai_card, fraud_card = first_card_with("ai:baseline"), first_card_with("fraud:baseline")
    definitions = {}
    for term_id, card_id in [("ai:baseline", ai_card), ("fraud:baseline", fraud_card)]:
        page.goto(f"{live_server}/card/{card_id}")
        page.locator(f'.term[data-term="{term_id}"]:visible').first.hover()
        page.locator("#popover").wait_for(state="visible", timeout=1500)
        definitions[term_id] = page.locator(".popover-definition").inner_text()
        page.mouse.move(2, 400)
    assert definitions["ai:baseline"] != definitions["fraud:baseline"]
    assert (
        "must beat" in definitions["ai:baseline"]
        and "new one must beat" in definitions["fraud:baseline"]
    )


def test_the_glossary_link_in_the_popover_lands_on_that_term(live_server, page):
    page.goto(f"{live_server}/card/F-06")
    page.locator('.term[data-term="fraud:credential-stuffing"]:visible').hover()
    page.locator("#popover").wait_for(state="visible")
    page.locator(".popover-link").click()
    page.wait_for_url("**/glossary#term-fraud:credential-stuffing")
    expect(page.locator("[id='term-fraud:credential-stuffing']")).to_be_visible()


def test_stop_underlining_a_fraud_term_is_remembered(live_server, page):
    page.goto(f"{live_server}/card/F-06")
    page.locator('.term[data-term="fraud:credential-stuffing"]:visible').hover()
    page.locator("#popover").wait_for(state="visible")
    with page.expect_response("**/api/hidden-term"):
        page.get_by_role("button", name="Stop underlining this").click()
    page.reload()
    expect(page.locator('.term[data-term="fraud:credential-stuffing"]')).to_have_count(0)


def test_no_fraud_card_scrolls_sideways_at_360_px(live_server, page, fraud_content):
    page.set_viewport_size({"width": 360, "height": 740})
    too_wide = []
    for card in fraud_content.cards:
        page.goto(f"{live_server}/card/{card['id']}")
        overflow = page.evaluate(
            "document.documentElement.scrollWidth - document.documentElement.clientWidth"
        )
        if overflow > 0:
            too_wide.append((card["id"], overflow))
    assert too_wide == []


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_fraud_pages_fit_360_px_in_both_themes(live_server, page, theme):
    page.set_viewport_size({"width": 360, "height": 740})
    page.goto(f"{live_server}/track/fraud")
    page.request.post(
        f"{live_server}/api/setting",
        data={"key": "theme", "value": theme},
        headers={"Origin": live_server},
    )
    for path in FRAUD_PAGES:
        page.goto(live_server + path)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), path
        assert page.evaluate("document.documentElement.dataset.theme") == theme


def test_the_wide_dataset_table_scrolls_inside_its_own_box(live_server, page):
    page.set_viewport_size({"width": 360, "height": 740})
    page.goto(f"{live_server}/track/fraud")
    page.goto(f"{live_server}/projects")
    page.get_by_text("Datasets").click()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def test_fraud_pages_make_no_request_outside_the_app(live_server, page):
    outside = []
    host = urlparse(live_server).netloc
    page.on(
        "request",
        lambda request: (
            outside.append(request.url) if urlparse(request.url).netloc != host else None
        ),
    )
    page.goto(f"{live_server}/track/fraud")
    for path in [*FRAUD_PAGES, "/card/F-06", "/card/F-48"]:
        page.goto(live_server + path)
    assert outside == []


# ---- both tracks, both themes, phone and desktop width

PAGES_PER_TRACK = {
    "ai": [
        "/",
        "/path",
        "/course/engineering",
        "/projects",
        "/glossary",
        "/card/E-09",
        "/card/M-12",
    ],
    "fraud": ["/", "/path", "/course/fraud", "/projects", "/glossary", "/card/F-06", "/card/F-23"],
}


@pytest.mark.parametrize("width", [360, 1000])
@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("track", ["ai", "fraud"])
def test_pages_fit_without_sideways_scroll_in_every_track_theme_and_width(
    live_server, page, track, theme, width
):
    page.set_viewport_size({"width": width, "height": 800})
    page.goto(f"{live_server}/track/{track}")
    page.request.post(
        f"{live_server}/api/setting",
        data={"key": "theme", "value": theme},
        headers={"Origin": live_server},
    )
    for path in PAGES_PER_TRACK[track]:
        page.goto(live_server + path)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), path
        assert page.evaluate("document.documentElement.dataset.theme") == theme
        # the text is readable: not the same colour as its background
        text_colour, background = page.evaluate(
            "[getComputedStyle(document.body).color, "
            "getComputedStyle(document.body).backgroundColor]"
        )
        assert text_colour != background
