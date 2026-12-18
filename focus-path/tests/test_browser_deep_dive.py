"""The deep dive in a real browser: closed by default, keyboard, chips, quiz, Copy, glossary."""

import re

import pytest
from playwright.sync_api import expect

pytestmark = pytest.mark.browser

SECTION_TITLES = [
    "How it works",
    "Worked example",
    "In code",
    "When to use it",
    "Common mistakes",
    "Check yourself",
    "Read for this card",
]


@pytest.fixture()
def wide_page(browser):
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    context.grant_permissions(["clipboard-read", "clipboard-write"])
    page = context.new_page()
    yield page
    context.close()


def deep_is_open(page):
    return page.evaluate("document.querySelector('#deep-dive').open")


# ---- closed by default, behind one button


def test_the_deep_dive_is_closed_when_a_card_loads(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    assert not deep_is_open(wide_page)
    expect(wide_page.locator(".deep-body")).to_be_hidden()
    button = wide_page.locator("#deep-dive > summary")
    expect(button).to_be_visible()
    expect(button).to_contain_text("Open deep dive (about")


def test_the_button_opens_and_closes_it(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.locator("#deep-dive > summary").click()
    expect(wide_page.locator(".deep-body")).to_be_visible()
    expect(wide_page.locator("#deep-dive > summary")).to_contain_text("Close deep dive")
    wide_page.locator("#deep-dive > summary").click()
    expect(wide_page.locator(".deep-body")).to_be_hidden()


def test_d_opens_and_closes_it_and_scrolls_to_it(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.keyboard.press("d")
    assert deep_is_open(wide_page)
    expect(wide_page.locator("#deep-dive > summary")).to_be_in_viewport()
    wide_page.keyboard.press("d")
    assert not deep_is_open(wide_page)


def test_d_is_ignored_while_typing_in_a_note(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.get_by_text("My note").click()
    wide_page.locator("#note-text").fill("")
    wide_page.locator("#note-text").type("d d d")
    assert not deep_is_open(wide_page)


def test_a_card_you_come_back_to_starts_closed_again(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.keyboard.press("d")
    assert deep_is_open(wide_page)
    wide_page.goto(f"{live_server}/card/E-10")
    wide_page.goto(f"{live_server}/card/E-09")
    assert not deep_is_open(wide_page)


def test_the_always_open_setting_opens_every_deep_dive_until_it_is_turned_off(
    live_server, wide_page
):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.locator(".settings > summary").click()
    with wide_page.expect_response("**/api/setting"):
        wide_page.get_by_label("Always open deep dives").check()
    wide_page.goto(f"{live_server}/card/M-04")
    assert deep_is_open(wide_page)
    wide_page.goto(f"{live_server}/card/E-09")
    assert deep_is_open(wide_page)
    wide_page.locator(".settings > summary").click()
    with wide_page.expect_response("**/api/setting"):
        wide_page.get_by_label("Always open deep dives").uncheck()
    wide_page.goto(f"{live_server}/card/E-09")
    assert not deep_is_open(wide_page)


# ---- section chips


def test_the_chips_are_the_sections_the_card_has_in_order(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.keyboard.press("d")
    expect(wide_page.locator(".chips .chip")).to_have_text(SECTION_TITLES)


def test_a_chip_jumps_to_its_section(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.keyboard.press("d")
    wide_page.locator(".chip", has_text="Common mistakes").click()
    heading = wide_page.locator("#deep-common-mistakes > h2")
    expect(heading).to_be_in_viewport()
    box = heading.bounding_box()
    assert box["y"] >= 56  # not hidden under the top bar


def test_a_link_to_a_place_inside_a_closed_deep_dive_opens_it(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09#deep-common-mistakes")
    assert deep_is_open(wide_page)
    expect(wide_page.locator("#deep-common-mistakes > h2")).to_be_in_viewport()


def test_a_search_hit_in_the_deep_dive_opens_the_deep_dive(live_server, wide_page):
    wide_page.goto(f"{live_server}/search?q=allclose")
    wide_page.get_by_role("link", name="Attention: each token looks around").click()
    wide_page.wait_for_url("**/card/E-09#deep-dive")
    assert deep_is_open(wide_page)
    expect(wide_page.locator(".deep-body")).to_be_visible()


# ---- the quiz


def test_quiz_answers_are_hidden_until_asked_and_each_has_its_own_button(
    live_server, wide_page, content
):
    quiz = content.cards_by_id["E-09"]["deep_quiz"]
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.keyboard.press("d")
    answers = wide_page.locator(".quiz-answer-text")
    expect(answers).to_have_count(len(quiz))
    for index in range(len(quiz)):
        expect(answers.nth(index)).to_be_hidden()
    buttons = wide_page.locator(".quiz-answer > summary")
    expect(buttons).to_have_count(len(quiz))
    buttons.nth(1).click()
    expect(answers.nth(1)).to_be_visible()
    expect(answers.nth(1)).to_have_text(quiz[1][1])
    expect(answers.nth(0)).to_be_hidden()
    expect(answers.nth(2)).to_be_hidden()


def test_showing_a_quiz_answer_does_not_change_the_card_status(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.keyboard.press("d")
    wide_page.locator(".quiz-answer > summary").first.click()
    wide_page.wait_for_timeout(400)
    expect(wide_page.locator(".card")).to_have_attribute("data-status", "new")
    wide_page.reload()
    expect(wide_page.locator(".card")).to_have_attribute("data-status", "new")
    expect(wide_page.locator('#sidebar .side-card[aria-current="page"]')).to_have_attribute(
        "data-status", "new"
    )


def test_only_the_main_buttons_change_the_status(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.locator(".answer > summary").click()
    with wide_page.expect_response("**/api/progress"):
        wide_page.locator('.rating [data-rating="review"]').click()
    expect(wide_page.locator(".card")).to_have_attribute("data-status", "review")
    wide_page.keyboard.press("d")
    wide_page.locator(".quiz-answer > summary").first.click()
    wide_page.wait_for_timeout(300)
    expect(wide_page.locator(".card")).to_have_attribute("data-status", "review")


# ---- code: highlighting and Copy


def test_the_python_in_the_deep_dive_is_coloured(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.keyboard.press("d")
    expect(wide_page.locator(".code-block .hljs-keyword").first).to_be_attached()
    colours = wide_page.evaluate(
        "[...document.querySelectorAll('.code-block .hljs-keyword')]"
        ".map(e => getComputedStyle(e).color)"
    )
    body = wide_page.evaluate("getComputedStyle(document.querySelector('.code-block code')).color")
    assert colours and all(colour != body for colour in colours)


def clipboard_text(page):
    """Edge on Windows hands clipboard text back with CRLF line ends; the file has LF."""
    return page.evaluate("navigator.clipboard.readText()").replace("\r\n", "\n")


def test_copy_puts_exactly_the_code_on_the_clipboard(live_server, wide_page, content):
    python_block = re.search(
        r"```python\n(.*?)```", dict(content.cards_by_id["E-09"]["deep_sections"])["In code"], re.S
    )[1]
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.keyboard.press("d")
    button = wide_page.locator("#deep-dive .copy-button").first
    button.click()
    expect(button).to_have_text("Copied")
    assert clipboard_text(wide_page) == python_block
    expect(button).to_have_text("Copy", timeout=4000)


def test_copy_works_for_every_card_that_has_code(live_server, wide_page, all_content):
    """The text copied is the text in the file, for a sample of cards across both tracks."""
    sample = ["M-04", "R-12", "I-07", "S-09", "F-10", "F-30"]
    for card_id in sample:
        card = all_content.cards_by_id[card_id]
        block = re.search(r"```\w*\n(.*?)```", dict(card["deep_sections"])["In code"], re.S)[1]
        wide_page.goto(f"{live_server}/card/{card_id}")
        wide_page.keyboard.press("d")
        wide_page.locator("#deep-dive .copy-button").first.click()
        wide_page.wait_for_function(
            "document.querySelector('#deep-dive .copy-button').textContent === 'Copied'"
        )
        assert clipboard_text(wide_page) == block, card_id


def test_the_app_never_runs_the_code(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.keyboard.press("d")
    assert wide_page.locator(".code-block").first.get_by_role("button").count() == 1  # Copy only


# ---- reading list


def test_reading_links_open_in_a_new_tab_and_are_small_text(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.keyboard.press("d")
    link = wide_page.locator("#deep-read-for-this-card a").first
    expect(link).to_have_attribute("target", "_blank")
    expect(link).to_have_attribute("rel", re.compile("noopener"))
    size = wide_page.evaluate(
        "parseFloat(getComputedStyle("
        "document.querySelector('#deep-read-for-this-card .prose')).fontSize)"
    )
    assert size < 19


def test_a_card_without_sources_says_so_exactly(live_server, wide_page, content):
    card = next(
        card
        for card in content.cards
        if dict(card["deep_sections"])["Read for this card"].strip()
        == "Written from general knowledge."
    )
    wide_page.goto(f"{live_server}/card/{card['id']}")
    wide_page.keyboard.press("d")
    expect(wide_page.locator("#deep-read-for-this-card .prose")).to_have_text(
        "Written from general knowledge."
    )


# ---- glossary in the deep dive


def test_a_term_in_the_deep_dive_shows_its_popover(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.keyboard.press("d")
    term = wide_page.locator("#deep-how-it-works .term").first
    term.hover()
    popover = wide_page.locator("#popover")
    expect(popover).to_be_visible()
    expect(popover.locator(".popover-definition")).not_to_be_empty()
    wide_page.keyboard.press("Escape")
    expect(popover).to_be_hidden()


def test_a_term_is_underlined_again_in_the_deep_dive(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.keyboard.press("d")
    short = wide_page.locator(
        '.big-idea .term[data-term="ai:token"], .explanation .term[data-term="ai:token"]'
    )
    deep = wide_page.locator('.deep-body .term[data-term="ai:token"]')
    assert short.count() == 1 and deep.count() == 1


def test_stop_underlining_removes_the_term_in_both_layers(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.keyboard.press("d")
    wide_page.locator('.explanation .term[data-term="ai:softmax"]').first.hover()
    with wide_page.expect_response("**/api/hidden-term"):
        wide_page.get_by_role("button", name="Stop underlining this").click()
    expect(wide_page.locator('.term[data-term="ai:softmax"]')).to_have_count(0)
    wide_page.reload()
    wide_page.keyboard.press("d")
    expect(wide_page.locator('.term[data-term="ai:softmax"]')).to_have_count(0)
    expect(wide_page.locator('.term[data-term="ai:token"]')).not_to_have_count(0)


def test_the_underlines_switch_also_turns_off_the_deep_dive_underlines(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.locator(".settings > summary").click()
    with wide_page.expect_response("**/api/setting"):
        wide_page.get_by_label("Underline terms that have help").uncheck()
    wide_page.wait_for_load_state()
    wide_page.keyboard.press("d")
    expect(wide_page.locator(".term")).to_have_count(0)


def test_nothing_in_a_code_block_is_underlined(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.keyboard.press("d")
    assert wide_page.locator(".code-block .term").count() == 0


# ---- keyboard


def test_the_deep_dive_can_be_used_with_the_keyboard_alone(live_server, wide_page):
    wide_page.goto(f"{live_server}/card/E-09")
    wide_page.locator("#deep-dive > summary").focus()
    wide_page.keyboard.press("Enter")
    assert deep_is_open(wide_page)
    wide_page.locator(".chip", has_text="Check yourself").focus()
    wide_page.keyboard.press("Enter")
    expect(wide_page.locator("#deep-check-yourself > h2")).to_be_in_viewport()
    wide_page.locator(".quiz-answer > summary").first.focus()
    wide_page.keyboard.press("Enter")
    expect(wide_page.locator(".quiz-answer-text").first).to_be_visible()
    wide_page.locator("#deep-dive .copy-button").first.focus()
    wide_page.keyboard.press("Enter")
    expect(wide_page.locator("#deep-dive .copy-button").first).to_have_text("Copied")
