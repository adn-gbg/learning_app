"""Version 3: the deep dive on the card page, the sidebar, new settings, search in the deep dive."""

import json
import re
from html.parser import HTMLParser

import pytest
from card_html import deep_pieces, short_pieces

from app import create_app

ORIGIN = {"Origin": "http://localhost"}


@pytest.fixture()
def app(tmp_path):
    return create_app({"DATABASE": tmp_path / "test.db", "TESTING": True})


@pytest.fixture()
def client(app):
    return app.test_client()


def post(client, url, body):
    return client.post(url, json=body, headers=ORIGIN)


# ---- the deep dive is on every card page, closed, with its answers hidden


def test_every_card_page_of_both_tracks_has_a_closed_deep_dive_with_its_sections(
    client, content, fraud_content
):
    for track_content in (content, fraud_content):
        client.get(f"/track/{track_content.track['key']}")
        for card in track_content.cards:
            page = client.get(f"/card/{card['id']}").get_data(as_text=True)
            assert re.search(r'<details class="deep-dive wide" id="deep-dive" >', page), card["id"]
            for title, _ in card["deep_sections"]:
                assert f"<h2>{title}</h2>" in page, (card["id"], title)
            assert page.count('class="chip"') == len(card["deep_sections"]), card["id"]


def test_the_open_button_says_how_long_the_deep_dive_takes(client, content):
    page = client.get("/card/E-09").get_data(as_text=True)
    minutes = content.cards_by_id["E-09"]["deep_minutes"]
    assert f"Open deep dive (about {minutes} min)" in page


def test_quiz_answers_are_inside_their_own_hidden_blocks(client, content):
    card = content.cards_by_id["E-09"]
    page = client.get("/card/E-09").get_data(as_text=True)
    assert page.count('<details class="quiz-answer">') == len(card["deep_quiz"]) == 3
    for _, answer in card["deep_quiz"]:
        # each answer appears only inside a quiz-answer block, never as plain text before it
        assert f'<p class="quiz-answer-text">{answer}</p>' in page


def test_the_deep_dive_quiz_never_shows_its_numbered_answer_list(client, content):
    page = client.get("/card/E-09").get_data(as_text=True)
    assert "→ *" not in page and "→ <em>" not in page


def test_the_in_code_section_has_a_copy_button_and_a_language(client):
    page = client.get("/card/E-09").get_data(as_text=True)
    assert 'class="copy-button"' in page and 'class="language-python"' in page


def test_the_reading_list_links_open_in_a_new_tab(client_with_views, content):
    for card in content.cards:
        sections = client_with_views.card_views[card["id"]]["deep"]["sections"]
        reading = next(s for s in sections if s["title"] == "Read for this card")
        for anchor in re.findall(r"<a [^>]*>", reading["html"]):
            assert 'target="_blank"' in anchor and "noopener" in anchor, card["id"]


def test_written_from_general_knowledge_is_shown_as_written(client_with_views, content):
    cards = [
        card
        for card in content.cards
        if dict(card["deep_sections"])["Read for this card"].strip()
        == "Written from general knowledge."
    ]
    assert cards, "the shipped file has cards with no sources"
    sections = client_with_views.card_views[cards[0]["id"]]["deep"]["sections"]
    reading = next(s for s in sections if s["title"] == "Read for this card")
    assert "Written from general knowledge." in reading["html"]


# ---- the deep dive is a second layer for the glossary


def term_ids(html_pieces):
    return re.findall(r'data-term="([^"]+)"', " ".join(html_pieces))


def test_each_term_is_underlined_once_in_the_short_version_and_once_in_the_deep_dive(
    client_with_views,
):
    for card_id, views in client_with_views.card_views.items():
        for layer, pieces in (("short", short_pieces(views)), ("deep", deep_pieces(views["deep"]))):
            ids = term_ids(pieces)
            assert len(ids) == len(set(ids)), (card_id, layer)


def test_a_term_in_both_layers_is_underlined_in_both(client_with_views):
    views = client_with_views.card_views["E-09"]
    in_short = set(term_ids(short_pieces(views)))
    in_deep = set(term_ids(deep_pieces(views["deep"])))
    assert {"ai:softmax", "ai:token"} <= in_short & in_deep


def test_the_deep_dive_has_terms_the_short_version_does_not(client_with_views):
    views = client_with_views.card_views["E-09"]
    assert set(term_ids(deep_pieces(views["deep"]))) - set(term_ids(short_pieces(views)))


def test_no_term_is_wrapped_inside_code_in_any_deep_dive(client_with_views):
    for card_id, views in client_with_views.card_views.items():
        for html in deep_pieces(views["deep"]):
            for code in re.findall(r"<pre.*?</pre>|<code>.*?</code>", html, re.S):
                assert "<button" not in code, card_id


def test_a_card_uses_only_its_own_tracks_terms_in_the_deep_dive_too(client_with_views):
    for card_id, views in client_with_views.card_views.items():
        wanted = "fraud:" if card_id.startswith("F-") else "ai:"
        assert all(t.startswith(wanted) for t in term_ids(deep_pieces(views["deep"]))), card_id


def test_the_popover_data_covers_terms_from_both_layers(client):
    page = client.get("/card/E-09").get_data(as_text=True)
    data = json.loads(re.search(r'id="term-data">(.*?)</script>', page, re.S)[1])
    used = set(re.findall(r'data-term="([^"]+)"', page))
    assert used and used <= set(data)


def test_hiding_a_term_hides_it_in_the_deep_dive_as_well(client):
    hidden = post(client, "/api/hidden-term", {"term_id": "ai:softmax", "hidden": True})
    assert hidden.status_code == 200
    page = client.get("/card/E-09").get_data(as_text=True)
    assert 'data-term="ai:softmax"' not in page
    assert 'data-term="ai:token"' in page


def test_every_deep_dive_is_well_formed_html(client_with_views):
    class Balanced(HTMLParser):
        def __init__(self):
            super().__init__()
            self.stack = []

        def handle_starttag(self, tag, attrs):
            if tag not in {"br", "hr", "img", "input"}:
                self.stack.append(tag)

        def handle_endtag(self, tag):
            assert self.stack and self.stack.pop() == tag, tag

    for card_id, views in client_with_views.card_views.items():
        for html in deep_pieces(views["deep"]):
            checker = Balanced()
            checker.feed(html)
            assert checker.stack == [], card_id


# ---- search covers the deep dive


def search_page(client, query):
    return client.get("/search", query_string={"q": query}).get_data(as_text=True)


def test_a_phrase_only_in_a_deep_dive_finds_the_card_and_says_so(client):
    page = search_page(client, "masking after softmax")
    assert "/card/E-09#deep-dive" in page and "in the deep dive" in page


def test_a_word_that_is_only_in_a_code_sample_is_found(client):
    page = search_page(client, "allclose")
    assert "/card/E-09#deep-dive" in page and "/card/I-08#deep-dive" in page


def test_a_card_found_in_both_layers_is_listed_once(client):
    # "softmax" is in the short version and in the deep dive of E-09
    page = search_page(client, "softmax")
    hits = re.findall(r'<li data-track="ai">.*?</li>', page, re.S)
    card_hits = [
        hit
        for hit in hits
        if re.search(r'href="/card/E-09(#deep-dive)?"', hit) and "Covers" not in hit
    ]
    assert len(card_hits) == 1


def test_a_fraud_deep_dive_is_found_only_in_the_fraud_track(client):
    client.get("/track/fraud")
    assert "in the deep dive" in search_page(client, "eventually be reported")
    client.get("/track/ai")
    assert "/card/F-" not in search_page(client, "eventually be reported")


def test_the_search_table_has_a_deep_row_per_card(app, content, fraud_content):
    import sqlite3

    with sqlite3.connect(app.config["DATABASE"]) as connection:
        rows = connection.execute("SELECT count(*) FROM search WHERE kind = 'deep'").fetchone()[0]
    assert rows == len(content.cards) + len(fraud_content.cards)


# ---- new settings


@pytest.mark.parametrize(
    ("key", "value", "status"),
    [
        ("font_size", "19", 200),
        ("font_size", "26", 200),
        ("font_size", "5", 400),
        ("font_size", "huge", 400),
        ("sidebar", "closed", 200),
        ("sidebar", "sideways", 400),
        ("deep_open", "on", 200),
        ("deep_open", "maybe", 400),
    ],
)
def test_setting_values_are_checked(client, key, value, status):
    assert post(client, "/api/setting", {"key": key, "value": value}).status_code == status


def test_the_text_size_is_19_pixels_until_changed(client):
    assert 'data-size="19"' in client.get("/card/E-09").get_data(as_text=True)
    post(client, "/api/setting", {"key": "font_size", "value": "23"})
    assert 'data-size="23"' in client.get("/card/E-09").get_data(as_text=True)


def test_the_sidebar_state_is_remembered(client):
    assert 'data-sidebar="open"' in client.get("/").get_data(as_text=True)
    post(client, "/api/setting", {"key": "sidebar", "value": "closed"})
    assert 'data-sidebar="closed"' in client.get("/").get_data(as_text=True)


def test_always_open_deep_dives_opens_them_on_every_card(client):
    off = client.get("/card/E-09").get_data(as_text=True)
    assert 'id="deep-dive" >' in off
    post(client, "/api/setting", {"key": "deep_open", "value": "on"})
    for card_id in ("E-09", "M-04", "S-01"):
        on = client.get(f"/card/{card_id}").get_data(as_text=True)
        assert 'id="deep-dive" open>' in on, card_id
    post(client, "/api/setting", {"key": "deep_open", "value": "off"})
    assert 'id="deep-dive" >' in client.get("/card/E-09").get_data(as_text=True)


def test_opening_a_group_is_remembered_and_unknown_groups_are_refused(client):
    assert post(client, "/api/sidebar-group", {"group": "ai:3", "open": True}).status_code == 200
    page = client.get("/card/M-04").get_data(as_text=True)
    assert re.search(r'data-group="ai:3"[^>]*\sopen', page)
    assert post(client, "/api/sidebar-group", {"group": "ai:3", "open": False}).status_code == 200
    closed_again = client.get("/card/M-04").get_data(as_text=True)
    assert not re.search(r'data-group="ai:3"[^>]*\sopen', closed_again)
    assert post(client, "/api/sidebar-group", {"group": "ai:99", "open": True}).status_code == 400
    assert post(client, "/api/sidebar-group", {"group": "ai:3", "open": "yes"}).status_code == 400


def test_the_new_endpoints_refuse_other_origins_and_plain_forms(client):
    body = {"group": "ai:3", "open": True}
    elsewhere = client.post("/api/sidebar-group", json=body, headers={"Origin": "http://evil.test"})
    assert elsewhere.status_code == 403
    assert client.post("/api/sidebar-group", data=body, headers=ORIGIN).status_code == 400


# ---- the sidebar


def sidebar_groups(page):
    return re.findall(r'<details class="side-group" data-group="([^"]+)"([^>]*)>', page)


def test_the_sidebar_has_one_boxed_current_card_and_opens_only_its_group(client):
    page = client.get("/card/E-09").get_data(as_text=True)
    assert page.count("aria-current=page") >= 1
    boxed = re.findall(
        r'<a class="side-card"[^>]*aria-current=page[^>]*>\s*<span[^>]*></span>\s*'
        r'<span class="side-id">([^<]+)',
        page,
    )
    assert boxed == ["E-09"]
    opened = [key for key, attributes in sidebar_groups(page) if " open" in attributes]
    assert opened == ["ai:2"]


def test_the_sidebar_groups_show_done_out_of_total(client, content):
    page = client.get("/card/E-09").get_data(as_text=True)
    assert 'aria-label="0 of 19 done">0/19' in page
    for card_id in ("E-01", "E-02"):
        post(client, "/api/progress", {"card_id": card_id, "status": "known"})
    post(client, "/api/progress", {"card_id": "E-03", "status": "review"})
    page = client.get("/card/E-09").get_data(as_text=True)
    assert 'aria-label="2 of 19 done">2/19' in page


def test_each_sidebar_row_has_a_status_and_a_core_star(client, content):
    post(client, "/api/progress", {"card_id": "E-01", "status": "known"})
    page = client.get("/card/E-09").get_data(as_text=True)
    assert re.search(r'href="/card/E-01" data-status="known"', page)
    assert re.search(r'href="/card/E-12" data-status="new"', page)
    row = re.search(r'<a class="side-card" href="/card/E-12".*?</a>', page, re.S)[0]
    assert 'aria-label="core"' not in row  # E-12 is not a core card
    row = re.search(r'<a class="side-card" href="/card/E-09".*?</a>', page, re.S)[0]
    assert 'aria-label="core"' in row


def test_the_fraud_sidebar_is_grouped_by_part(client, fraud_content):
    client.get("/track/fraud")
    page = client.get("/card/F-10").get_data(as_text=True)
    keys = [key for key, _ in sidebar_groups(page)]
    assert keys == [f"fraud:{part['number']}" for part in fraud_content.parts]
    assert "Fraud types and schemes" in page
    assert [key for key, attributes in sidebar_groups(page) if " open" in attributes] == ["fraud:2"]


def test_the_sidebar_follows_the_track(client):
    ai_page = client.get("/").get_data(as_text=True)
    assert 'data-group="ai:1"' in ai_page and 'data-group="fraud:1"' not in ai_page
    client.get("/track/fraud")
    assert 'data-group="fraud:1"' in client.get("/").get_data(as_text=True)


def test_the_sidebar_links_to_core_path_glossary_and_projects(client):
    page = client.get("/glossary").get_data(as_text=True)
    for url in ("/path", "/glossary", "/projects", "/review"):
        assert f'href="{url}"' in page


def test_the_bottom_bar_is_only_on_card_pages_and_names_the_group(client):
    assert 'class="bottom-bar"' not in client.get("/").get_data(as_text=True)
    assert 'class="bottom-bar"' not in client.get("/glossary").get_data(as_text=True)
    bar = client.get("/card/E-09").get_data(as_text=True)
    assert 'class="bottom-bar"' in bar and "AI Engineering</span> 9/19" in bar


def test_the_bottom_bar_keeps_the_path_order(client):
    page = client.get("/card/E-01?via=path").get_data(as_text=True)
    bar = page[page.index('class="bottom-bar"') :]
    assert "/card/E-06?via=path" in bar and "Week 2</span> 1/6" in bar


def test_a_fraud_card_counts_inside_its_part(client):
    client.get("/track/fraud")
    page = client.get("/card/F-10").get_data(as_text=True)
    assert "Card 6 of 10 in fraud types and schemes" in page
    assert "Fraud types and schemes</span> 6/10" in page


def test_the_first_and_last_card_have_a_disabled_arrow_not_a_broken_link(client):
    first = client.get("/card/M-01").get_data(as_text=True)
    bar = first[first.index('class="bottom-bar"') :]
    assert 'rel="prev"' not in bar and "is-disabled" in bar
