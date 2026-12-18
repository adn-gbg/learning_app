"""The hover glossary in a real browser: mouse, keyboard and touch."""

import pytest

pytestmark = pytest.mark.browser

CARD = "E-09"  # many terms: softmax, attention, query key value, ...


def open_card(page, live_server, card_id=CARD):
    page.goto(f"{live_server}/card/{card_id}")
    return page.locator(".term:visible")


def popover_is_open(page):
    return page.locator("#popover").is_visible()


def test_hover_opens_after_a_short_delay_with_all_the_parts(live_server, page):
    terms = open_card(page, live_server)
    softmax = page.locator('.term[data-term="ai:softmax"]:visible')
    softmax.hover()
    page.locator("#popover").wait_for(state="visible", timeout=1500)
    popover = page.locator("#popover")
    assert "softmax" in popover.locator(".popover-term").inner_text()
    assert popover.locator(".popover-tag").inner_text() == "math"
    assert "probabilities" in popover.locator(".popover-definition").inner_text()
    assert popover.locator(".popover-example").inner_text().startswith("e.g. ")
    assert popover.locator(".popover-link").get_attribute("href").endswith("#term-ai:softmax")
    assert terms.count() > 3


def test_popover_stays_open_while_the_pointer_is_inside_it(live_server, page):
    open_card(page, live_server)
    page.locator('.term[data-term="ai:softmax"]:visible').hover()
    page.locator("#popover").wait_for(state="visible")
    box = page.locator("#popover").bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.wait_for_timeout(600)
    assert popover_is_open(page)
    page.mouse.move(5, 400)
    page.locator("#popover").wait_for(state="hidden", timeout=2000)


def test_keyboard_focus_opens_and_escape_closes_and_returns_focus(live_server, page):
    open_card(page, live_server)
    page.keyboard.press("Tab")
    page.keyboard.press("Enter")  # the skip link: past the top bar and the sidebar
    for _ in range(40):
        page.keyboard.press("Tab")
        if page.evaluate("document.activeElement.classList.contains('term')"):
            break
    term_id = page.evaluate("document.activeElement.dataset.term")
    assert popover_is_open(page)
    # the next Tab goes into the popover (its link), then Escape returns to the term
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.classList.contains('popover-link')")
    assert popover_is_open(page)
    page.keyboard.press("Escape")
    assert not popover_is_open(page)
    assert page.evaluate("document.activeElement.dataset.term") == term_id


def test_tabbing_past_the_popover_leaves_the_first_term(live_server, page):
    open_card(page, live_server)
    first = page.locator(".term:visible").first
    first.focus()
    first_name = page.locator(".popover-term").inner_text()
    for _ in range(3):  # popover link, hide button, then on to the next thing
        page.keyboard.press("Tab")
    page.wait_for_timeout(400)
    # either closed, or now showing the next term's help, never still the first term's
    assert not popover_is_open(page) or page.locator(".popover-term").inner_text() != first_name


def test_tabbing_from_a_term_to_a_non_term_closes_the_popover(live_server, page):
    open_card(page, live_server, "S-12")
    last = page.locator(".term:visible").last
    last.focus()
    assert popover_is_open(page)
    for _ in range(3):
        page.keyboard.press("Tab")
    page.locator("#popover").wait_for(state="hidden", timeout=2000)


def test_outside_click_and_escape_close_it(live_server, page):
    open_card(page, live_server)
    page.locator(".term:visible").first.click()
    assert popover_is_open(page)
    page.mouse.click(960, 400)  # blank margin beside the text
    assert not popover_is_open(page)
    page.locator(".term:visible").first.click()
    assert popover_is_open(page)
    page.keyboard.press("Escape")
    assert not popover_is_open(page)


def test_tap_opens_and_tapping_elsewhere_closes(live_server, browser):
    context = browser.new_context(has_touch=True, viewport={"width": 360, "height": 740})
    page = context.new_page()
    open_card(page, live_server)
    page.locator(".term:visible").first.tap()
    page.locator("#popover").wait_for(state="visible", timeout=1500)
    page.locator("h1").tap()
    page.locator("#popover").wait_for(state="hidden", timeout=1500)
    context.close()


def test_opening_does_not_move_the_page(live_server, page):
    open_card(page, live_server)
    term = page.locator('.term[data-term="ai:softmax"]:visible')
    before = page.evaluate(
        "({h: document.documentElement.scrollHeight, y: scrollY, "
        "top: document.querySelector('.section-check').getBoundingClientRect().top})"
    )
    term_box_before = term.bounding_box()
    term.hover()
    page.locator("#popover").wait_for(state="visible")
    after = page.evaluate(
        "({h: document.documentElement.scrollHeight, y: scrollY, "
        "top: document.querySelector('.section-check').getBoundingClientRect().top})"
    )
    assert before == after
    assert term.bounding_box() == term_box_before


@pytest.mark.parametrize("width", [360, 1000])
def test_popover_stays_inside_the_viewport_for_every_term(live_server, browser, width):
    context = browser.new_context(viewport={"width": width, "height": 700})
    page = context.new_page()
    outside = []
    for card_id in ["E-09", "I-14", "M-05"]:
        terms = open_card(page, live_server, card_id)
        for index in range(terms.count()):
            terms.nth(index).scroll_into_view_if_needed()
            terms.nth(index).click()
            box = page.locator("#popover").bounding_box()
            if not (
                box["x"] >= 0
                and box["y"] >= 0
                and box["x"] + box["width"] <= width
                and box["y"] + box["height"] <= 700
            ):
                outside.append((card_id, index, box))
    context.close()
    assert outside == []


def test_math_and_technical_terms_differ_by_tag_and_by_underline(live_server, page):
    open_card(page, live_server)
    math = page.locator('.term[data-term="ai:softmax"]:visible')
    tech = page.locator('.term[data-term="ai:attention"]:visible')
    style = "getComputedStyle(arguments[0])" and (
        "e => [getComputedStyle(e).textDecorationStyle, getComputedStyle(e).textDecorationColor]"
    )
    assert math.evaluate(style) != tech.evaluate(style)
    tech.hover()
    page.locator("#popover").wait_for(state="visible")
    assert page.locator(".popover-tag").inner_text() == "tech"


def test_stop_underlining_a_term_is_remembered(live_server, page):
    open_card(page, live_server)
    page.locator('.term[data-term="ai:softmax"]:visible').click()
    with page.expect_response("**/api/hidden-term"):
        page.get_by_text("Stop underlining this").click()
    assert page.locator('.term[data-term="ai:softmax"]').count() == 0
    assert "softmax" in page.locator(".card").inner_text()  # the words are still there
    page.reload()
    assert page.locator('.term[data-term="ai:softmax"]').count() == 0
    assert page.locator(".term:visible").count() > 0  # other terms are unaffected
    page.locator(".settings > summary").click()
    with page.expect_navigation():
        page.get_by_text("Underline them again").click()
    assert page.locator('.term[data-term="ai:softmax"]:visible').count() == 1


def test_the_i_know_these_switch_turns_all_underlines_off_and_on(live_server, page):
    open_card(page, live_server)
    assert page.locator(".term:visible").count() > 3
    page.locator(".settings > summary").click()
    with page.expect_navigation():
        page.get_by_label("Underline terms that have help").uncheck()
    assert page.locator(".term").count() == 0
    page.locator(".settings > summary").click()
    with page.expect_navigation():
        page.get_by_label("Underline terms that have help").check()
    assert page.locator(".term:visible").count() > 3


def test_keyboard_only_walk_through_one_card(live_server, page):
    page.goto(f"{live_server}/card/E-09?via=path")
    visited = []
    for _ in range(80):
        page.keyboard.press("Tab")
        label = page.evaluate(
            "document.activeElement.innerText.trim().slice(0, 30) || document.activeElement.tagName"
        )
        visited.append(label)
        if label == "Show answer":
            break
    assert "Show answer" in visited, visited
    page.keyboard.press("Space")
    assert page.locator(".check-answer").is_visible()
    for _ in range(10):
        page.keyboard.press("Tab")
        if page.evaluate("document.activeElement.getAttribute('rel')") == "next":
            break
    page.keyboard.press("Enter")
    page.wait_for_url("**/card/E-10?via=path")
