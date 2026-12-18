"""Version 3 page layout in a real browser: sizes, sidebar, bottom bar, text size, focus mode."""

import pytest
from playwright.sync_api import expect

pytestmark = pytest.mark.browser

DESKTOP = (1920, 1080)
LAPTOP = (1280, 800)
PHONE = (360, 740)

PAGES = ["/", "/path", "/glossary", "/projects", "/search?q=attention", "/course/engineering"]


@pytest.fixture()
def open_page(browser):
    """A page at a given size. Each call is a fresh browser context."""
    contexts = []

    def open_at(size, color_scheme="light"):
        context = browser.new_context(
            viewport={"width": size[0], "height": size[1]}, color_scheme=color_scheme
        )
        contexts.append(context)
        return context.new_page()

    yield open_at
    for context in contexts:
        context.close()


def box(page, selector):
    return page.locator(selector).first.bounding_box()


def has_no_sideways_scroll(page):
    return page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


# ---- the acceptance checks of section 1.8


def test_at_1920_by_1080_the_panel_is_wide_and_text_is_19_px(live_server, open_page):
    page = open_page(DESKTOP)
    page.goto(f"{live_server}/card/E-09")
    assert box(page, ".panel")["width"] >= 1000
    assert (
        page.evaluate("getComputedStyle(document.querySelector('.explanation p')).fontSize")
        == "19px"
    )
    assert has_no_sideways_scroll(page)


def test_text_column_is_at_most_820_px_with_a_1_7_line_height(live_server, open_page):
    page = open_page(DESKTOP)
    page.goto(f"{live_server}/card/E-09")
    paragraph = box(page, ".explanation p")
    assert 780 <= paragraph["width"] <= 820
    line_height = page.evaluate(
        "parseFloat(getComputedStyle(document.querySelector('.explanation p')).lineHeight)"
    )
    assert line_height == pytest.approx(19 * 1.7, abs=0.5)
    margin = page.evaluate(
        "parseFloat(getComputedStyle(document.querySelector('.explanation p')).marginBottom)"
    )
    assert margin == pytest.approx(19, abs=0.5)  # 1 em between paragraphs


def test_the_panel_is_at_most_1120_px_and_the_sidebar_280_px(live_server, open_page):
    page = open_page(DESKTOP)
    page.goto(f"{live_server}/card/E-09")
    assert box(page, ".panel")["width"] <= 1120
    assert box(page, "#sidebar")["width"] == 280


def test_the_big_idea_is_larger_than_the_body_text(live_server, open_page):
    page = open_page(DESKTOP)
    page.goto(f"{live_server}/card/E-09")
    sizes = page.evaluate(
        """() => ({
          idea: parseFloat(getComputedStyle(document.querySelector('.big-idea')).fontSize),
          body: parseFloat(getComputedStyle(document.querySelector('.explanation p')).fontSize),
          h1: parseFloat(getComputedStyle(document.querySelector('h1')).fontSize),
        })"""
    )
    assert sizes["idea"] > sizes["body"] * 1.3 and sizes["h1"] > sizes["idea"]


def test_at_1280_by_800_the_sidebar_and_the_text_column_fit(live_server, open_page):
    page = open_page(LAPTOP)
    page.goto(f"{live_server}/card/E-09")
    sidebar, panel, paragraph = (
        box(page, "#sidebar"),
        box(page, ".panel"),
        box(page, ".explanation p"),
    )
    assert sidebar["width"] == 280
    assert panel["x"] >= sidebar["x"] + sidebar["width"] - 1
    assert paragraph["x"] + paragraph["width"] <= 1280
    assert has_no_sideways_scroll(page)


@pytest.mark.parametrize("size", [DESKTOP, LAPTOP, PHONE])
@pytest.mark.parametrize("color_scheme", ["light", "dark"])
def test_no_page_scrolls_sideways_at_any_size_in_either_theme(
    live_server, open_page, size, color_scheme
):
    page = open_page(size, color_scheme)
    too_wide = []
    for path in PAGES + ["/card/E-09", "/card/E-11", "/card/I-07"]:
        page.goto(live_server + path)
        if not has_no_sideways_scroll(page):
            too_wide.append(path)
    page.goto(f"{live_server}/card/E-11")
    page.locator("#deep-dive > summary").click()  # the deep dive, open, is wide too
    if not has_no_sideways_scroll(page):
        too_wide.append("/card/E-11 with the deep dive open")
    assert too_wide == []


def test_every_card_with_its_deep_dive_open_fits_at_360_px(live_server, open_page, all_content):
    page = open_page(PHONE)
    page.goto(f"{live_server}/")
    page.request.post(
        f"{live_server}/api/setting",
        data={"key": "deep_open", "value": "on"},
        headers={"Origin": live_server},
    )
    too_wide = []
    for card_id in all_content.cards_by_id:
        page.goto(f"{live_server}/card/{card_id}")
        if not has_no_sideways_scroll(page):
            too_wide.append(card_id)
    assert too_wide == []


# ---- the sidebar


def test_the_sidebar_boxes_the_current_card_and_scrolls_it_into_view(live_server, open_page):
    page = open_page(LAPTOP)
    page.goto(f"{live_server}/card/E-19")
    current = page.locator('#sidebar .side-card[aria-current="page"]')
    expect(current).to_have_count(1)
    expect(current).to_contain_text("E-19")
    card_box, sidebar_box = current.bounding_box(), box(page, "#sidebar")
    assert sidebar_box["y"] <= card_box["y"] and (
        card_box["y"] + card_box["height"] <= sidebar_box["y"] + sidebar_box["height"]
    )


def test_a_card_far_down_the_list_is_scrolled_into_view_in_the_fraud_track_too(
    live_server, open_page
):
    page = open_page(LAPTOP)
    page.goto(f"{live_server}/card/S-29")
    current = page.locator('#sidebar .side-card[aria-current="page"]')
    card_box, sidebar_box = current.bounding_box(), box(page, "#sidebar")
    assert sidebar_box["y"] <= card_box["y"] <= sidebar_box["y"] + sidebar_box["height"]


def test_only_the_current_group_is_open_at_first(live_server, open_page):
    page = open_page(LAPTOP)
    page.goto(f"{live_server}/card/E-09")
    opened = page.locator("#sidebar .side-group[open]")
    expect(opened).to_have_count(1)
    expect(opened).to_have_attribute("data-group", "ai:2")


def test_a_group_the_learner_opens_stays_open_on_the_next_page(live_server, open_page):
    page = open_page(LAPTOP)
    page.goto(f"{live_server}/card/E-09")
    with page.expect_response("**/api/sidebar-group"):
        page.locator('#sidebar .side-group[data-group="ai:3"] > summary').click()
    page.goto(f"{live_server}/card/E-10")
    expect(page.locator('#sidebar .side-group[data-group="ai:3"]')).to_have_attribute("open", "")
    with page.expect_response("**/api/sidebar-group"):
        page.locator('#sidebar .side-group[data-group="ai:3"] > summary').click()
    page.goto(f"{live_server}/card/E-11")
    expect(page.locator('#sidebar .side-group[data-group="ai:3"]')).not_to_have_attribute(
        "open", ""
    )


def test_the_menu_button_and_b_collapse_the_sidebar_and_it_is_remembered(live_server, open_page):
    page = open_page(LAPTOP)
    page.goto(f"{live_server}/card/E-09")
    expect(page.locator("#sidebar")).to_be_visible()
    with page.expect_response("**/api/setting"):
        page.locator("#menu-button").click()
    expect(page.locator("#sidebar")).to_be_hidden()
    assert box(page, ".panel")["width"] >= 1000  # the panel takes the room
    page.reload()
    expect(page.locator("#sidebar")).to_be_hidden()
    expect(page.locator("#menu-button")).to_have_attribute("aria-expanded", "false")
    page.keyboard.press("b")
    expect(page.locator("#sidebar")).to_be_visible()
    expect(page.locator("#menu-button")).to_have_attribute("aria-expanded", "true")


def test_the_sidebar_has_its_own_scrollbar(live_server, open_page):
    page = open_page(LAPTOP)
    page.goto(f"{live_server}/card/E-09")
    scrolls = page.evaluate(
        "(() => { const s = document.querySelector('#sidebar'); "
        "return s.scrollHeight > s.clientHeight && getComputedStyle(s).overflowY === 'auto'; })()"
    )
    assert scrolls


def test_the_page_links_stay_at_the_top_of_the_sidebar_while_it_scrolls(live_server, open_page):
    page = open_page(LAPTOP)
    page.goto(f"{live_server}/card/S-20")
    for name in ("Core path", "Glossary", "Projects"):
        link = page.locator("#sidebar .side-links").get_by_role("link", name=name)
        expect(link).to_be_in_viewport()


# ---- narrow screens: the sidebar is a drawer


def test_on_a_phone_the_sidebar_is_a_drawer_behind_the_menu_button(live_server, open_page):
    page = open_page(PHONE)
    page.goto(f"{live_server}/card/E-09")
    expect(page.locator("#sidebar")).to_be_hidden()
    assert box(page, ".panel")["width"] == 360  # the panel is full width
    page.locator("#menu-button").click()
    expect(page.locator("#sidebar")).to_be_visible()
    expect(page.locator("#menu-button")).to_have_attribute("aria-expanded", "true")
    page.keyboard.press("Escape")
    expect(page.locator("#sidebar")).to_be_hidden()
    expect(page.locator("#menu-button")).to_be_focused()


def test_the_drawer_closes_when_the_page_behind_it_is_tapped(live_server, open_page):
    page = open_page(PHONE)
    page.goto(f"{live_server}/card/E-09")
    page.locator("#menu-button").click()
    page.mouse.click(350, 400)  # outside the 320 px drawer
    expect(page.locator("#sidebar")).to_be_hidden()


def test_drawer_links_are_not_reachable_by_tab_while_it_is_closed(live_server, open_page):
    page = open_page(PHONE)
    page.goto(f"{live_server}/card/E-09")
    reached = []
    for _ in range(12):
        page.keyboard.press("Tab")
        reached.append(page.evaluate("document.activeElement.closest('#sidebar') !== null"))
    assert not any(reached)


def test_the_drawer_has_the_page_links_and_search(live_server, open_page):
    page = open_page(PHONE)
    page.goto(f"{live_server}/card/E-09")
    page.locator("#menu-button").click()
    for name in ("Core path", "Glossary", "Projects", "Search"):
        expect(page.locator("#sidebar").get_by_role("link", name=name, exact=True)).to_be_visible()


def test_the_top_bar_fits_at_360_px_with_the_track_switch(live_server, open_page):
    page = open_page(PHONE)
    page.goto(f"{live_server}/card/E-09")
    header = box(page, ".site-header")
    assert header["width"] == 360
    right_edge = page.evaluate(
        "Math.max(...[...document.querySelectorAll('.site-header > *')]"
        ".filter(e => e.offsetParent !== null).map(e => e.getBoundingClientRect().right))"
    )
    assert right_edge <= 360


# ---- the bottom bar


def test_the_bottom_bar_is_fixed_and_never_covers_the_last_content(live_server, open_page):
    for size in (DESKTOP, PHONE):
        page = open_page(size)
        page.goto(f"{live_server}/card/E-09")
        bar_before = box(page, ".bottom-bar")
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        bar_after = box(page, ".bottom-bar")
        assert bar_before == bar_after  # fixed to the bottom of the window
        assert bar_after["y"] + bar_after["height"] == size[1]
        last_box = page.evaluate(
            "(() => { const items = document.querySelectorAll('.card > *'); "
            "const r = items[items.length - 1].getBoundingClientRect(); return r.bottom; })()"
        )
        assert last_box <= bar_after["y"]


def test_the_bottom_bar_has_course_pager_done_and_next(live_server, open_page):
    page = open_page(DESKTOP)
    page.goto(f"{live_server}/card/E-09")
    bar = page.locator(".bottom-bar")
    expect(bar).to_contain_text("AI Engineering")
    expect(bar.locator(".bar-position")).to_have_text("AI Engineering 9/19")
    expect(bar.get_by_role("button", name="Done")).to_be_visible()
    expect(bar.get_by_role("link", name="Next", exact=True)).to_have_attribute("href", "/card/E-10")
    expect(bar.get_by_role("link", name="Previous card")).to_have_attribute("href", "/card/E-08")


def test_the_next_button_goes_to_the_next_card(live_server, open_page):
    page = open_page(LAPTOP)
    page.goto(f"{live_server}/card/E-09")
    page.locator(".bottom-bar").get_by_role("link", name="Next", exact=True).click()
    page.wait_for_url("**/card/E-10")


def test_the_done_tick_marks_the_card_known_and_the_sidebar_shows_it_after_reload(
    live_server, open_page
):
    page = open_page(LAPTOP)
    page.goto(f"{live_server}/card/E-09")
    done = page.locator("[data-done]")
    expect(done).to_have_attribute("aria-pressed", "false")
    with page.expect_response("**/api/progress"):
        done.click()
    expect(done).to_have_attribute("aria-pressed", "true")
    expect(page.locator('.rating [data-rating="known"]')).to_have_attribute("aria-pressed", "true")
    page.reload()
    expect(page.locator("[data-done]")).to_have_attribute("aria-pressed", "true")
    expect(page.locator('#sidebar .side-card[aria-current="page"]')).to_have_attribute(
        "data-status", "known"
    )
    expect(page.locator('#sidebar .side-group[data-group="ai:2"] .side-count')).to_have_text("1/19")


def test_the_bottom_bar_is_only_on_card_pages(live_server, open_page):
    page = open_page(LAPTOP)
    for path in PAGES:
        page.goto(live_server + path)
        expect(page.locator(".bottom-bar")).to_have_count(0)


# ---- the top bar: text size, theme, search, breadcrumb


def test_text_size_buttons_change_the_size_and_it_is_remembered(live_server, open_page):
    page = open_page(LAPTOP)
    page.goto(f"{live_server}/card/E-09")
    size = "parseFloat(getComputedStyle(document.querySelector('.explanation p')).fontSize)"
    assert page.evaluate(size) == 19
    with page.expect_response("**/api/setting"):
        page.get_by_role("button", name="Larger text").first.click()
    assert page.evaluate(size) == 21
    page.reload()
    assert page.evaluate(size) == 21
    with page.expect_response("**/api/setting"):
        page.get_by_role("button", name="Smaller text").first.click()
    with page.expect_response("**/api/setting"):
        page.get_by_role("button", name="Smaller text").first.click()
    assert page.evaluate(size) == 17


def test_text_size_stops_at_both_ends(live_server, open_page):
    page = open_page(LAPTOP)
    page.goto(f"{live_server}/card/E-09")
    smaller = page.get_by_role("button", name="Smaller text").first
    for _ in range(6):
        if smaller.is_enabled():
            smaller.click()
    expect(smaller).to_be_disabled()
    assert page.evaluate("document.documentElement.dataset.size") == "15"
    assert has_no_sideways_scroll(page)
    larger = page.get_by_role("button", name="Larger text").first
    for _ in range(8):
        if larger.is_enabled():
            larger.click()
    expect(larger).to_be_disabled()
    assert page.evaluate("document.documentElement.dataset.size") == "26"
    assert has_no_sideways_scroll(page)


def test_text_size_is_in_settings_on_a_phone(live_server, open_page):
    page = open_page(PHONE)
    page.goto(f"{live_server}/card/E-09")
    expect(page.locator(".text-size")).to_be_hidden()
    page.locator(".settings > summary").click()
    page.locator(".text-size-in-settings").get_by_role("button", name="Larger text").click()
    assert page.evaluate("document.documentElement.dataset.size") == "21"


def test_the_theme_button_switches_theme_and_it_is_remembered(live_server, open_page):
    page = open_page(LAPTOP, "light")
    page.goto(f"{live_server}/card/E-09")
    button = page.locator("#theme-toggle")
    expect(button).to_have_text("Dark mode")
    with page.expect_response("**/api/setting"):
        button.click()
    assert page.evaluate("document.documentElement.dataset.theme") == "dark"
    expect(button).to_have_text("Light mode")
    page.reload()
    assert page.evaluate("document.documentElement.dataset.theme") == "dark"
    assert page.evaluate("getComputedStyle(document.body).backgroundColor") == "rgb(15, 16, 18)"


def test_the_page_background_is_tinted_and_the_panel_is_lighter(live_server, open_page):
    page = open_page(DESKTOP, "light")
    page.goto(f"{live_server}/card/E-09")
    colours = page.evaluate(
        "({page: getComputedStyle(document.body).backgroundColor, "
        "panel: getComputedStyle(document.querySelector('.panel')).backgroundColor})"
    )
    assert colours["page"] != colours["panel"]


def test_the_breadcrumb_names_the_course_and_card(live_server, open_page):
    page = open_page(DESKTOP)
    page.goto(f"{live_server}/card/E-09")
    expect(page.locator(".crumbs")).to_have_text("AI Engineering / E-09")
    page.get_by_role("link", name="Fraud", exact=True).click()
    page.goto(f"{live_server}/card/F-10")
    expect(page.locator(".crumbs")).to_have_text("Fraud Management / F-10")


def test_slash_focuses_the_search_box_in_the_top_bar(live_server, open_page):
    page = open_page(LAPTOP)
    page.goto(f"{live_server}/card/E-09")
    page.keyboard.press("/")
    expect(page.locator("#top-search")).to_be_focused()
    page.keyboard.type("allclose")  # typing in the box does not fire shortcuts
    page.keyboard.press("Enter")
    page.wait_for_url("**/search?q=allclose")
    expect(page.locator(".results")).to_contain_text("in the deep dive")


def test_slash_goes_to_the_search_page_on_a_phone(live_server, open_page):
    page = open_page(PHONE)
    page.goto(f"{live_server}/card/E-09")
    page.keyboard.press("/")
    page.wait_for_url("**/search")


# ---- focus mode, lab panel, code blocks


def test_focus_mode_hides_the_top_bar_and_sidebar_but_keeps_the_card_and_bottom_bar(
    live_server, open_page
):
    page = open_page(LAPTOP)
    page.goto(f"{live_server}/card/E-09")
    page.keyboard.press("f")
    expect(page.locator(".site-header")).to_be_hidden()
    expect(page.locator("#sidebar")).to_be_hidden()
    expect(page.locator(".card h1")).to_be_visible()
    expect(page.locator(".bottom-bar")).to_be_visible()
    page.keyboard.press("ArrowRight")
    page.wait_for_url("**/card/E-10")
    expect(page.locator(".site-header")).to_be_hidden()  # still on after moving
    page.keyboard.press("f")
    expect(page.locator(".site-header")).to_be_visible()
    expect(page.locator("#sidebar")).to_be_visible()


def test_the_lab_opens_in_a_panel_wider_than_the_text_and_at_least_16_by_9(live_server, open_page):
    page = open_page(DESKTOP)
    page.goto(f"{live_server}/card/E-09")
    page.get_by_role("button", name="Try it").click()
    lab = page.locator(".lab-panel.widget")
    expect(lab).to_be_visible()
    lab_box, text_box = lab.bounding_box(), box(page, ".explanation p")
    assert lab_box["width"] > text_box["width"] + 100
    assert lab_box["width"] <= 1040
    assert lab_box["height"] >= lab_box["width"] * 9 / 16 - 1
    assert has_no_sideways_scroll(page)


def test_a_wide_table_and_a_code_block_may_be_wider_than_the_text(live_server, open_page):
    page = open_page(DESKTOP)
    page.goto(f"{live_server}/card/E-11")
    page.locator("#deep-dive > summary").click()
    widths = page.evaluate(
        """() => ({
          text: document.querySelector('.explanation p').getBoundingClientRect().width,
          code: document.querySelector('.code-block').getBoundingClientRect().width,
        })"""
    )
    assert widths["text"] <= 820 < widths["code"] <= 1040


def test_code_does_not_wrap_and_scrolls_inside_its_box(live_server, open_page):
    page = open_page(PHONE)
    page.goto(f"{live_server}/card/E-09")
    page.locator("#deep-dive > summary").click()
    style = page.evaluate(
        "(() => { const pre = document.querySelector('.code-block pre'); "
        "const s = getComputedStyle(pre); "
        "return {white: s.whiteSpace, overflow: s.overflowX, "
        "scrolls: pre.scrollWidth > pre.clientWidth}; })()"
    )
    assert style == {"white": "pre", "overflow": "auto", "scrolls": True}
    assert has_no_sideways_scroll(page)


def test_arrow_keys_scroll_a_focused_code_block_instead_of_changing_card(live_server, open_page):
    page = open_page(LAPTOP)
    page.goto(f"{live_server}/card/E-09")
    page.locator("#deep-dive > summary").click()
    page.locator(".code-block pre").first.focus()
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(300)
    assert page.url.endswith("/card/E-09")


def test_reduced_motion_removes_the_drawer_slide(live_server, browser):
    context = browser.new_context(viewport={"width": 360, "height": 740}, reduced_motion="reduce")
    page = context.new_page()
    page.goto(f"{live_server}/card/E-09")
    assert page.evaluate(
        "getComputedStyle(document.querySelector('#sidebar')).transitionDuration"
    ) in (
        "0s",
        "0.001s",
    )
    context.close()
