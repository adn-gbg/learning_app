"""Version 2: two tracks (AI and fraud), one content file, one glossary and one place each."""

import re
import sqlite3

import pytest
from card_html import joined_html

from app import create_app, db
from app.content import (
    AllContent,
    Content,
    ContentError,
    load_content,
    parse_core_path,
    split_parts,
)
from tests.test_content import GOOD_CARD, make_text


@pytest.fixture()
def app(tmp_path):
    return create_app({"DATABASE": tmp_path / "test.db", "TESTING": True})


@pytest.fixture()
def client(app):
    return app.test_client()


def visible_text(page):
    return " ".join(re.sub(r"<[^>]+>", " ", page).split())


def post(client, url, data):
    return client.post(url, json=data, headers={"Origin": "http://localhost"})


# ---- the content files (spec 3.2)


def test_fraud_counts_match_the_spec(fraud_content):
    assert len(fraud_content.cards) == 52
    assert sum(card["core"] for card in fraud_content.cards) == 35
    assert fraud_content.lesson_count == 193
    assert len(fraud_content.terms) == 117


def test_ai_core_count_matches_the_updated_file(content):
    assert sum(card["core"] for card in content.cards) == 38


@pytest.mark.parametrize("track_content", ["content", "fraud_content"])
def test_the_star_marks_exactly_the_cards_on_the_core_path(track_content, request):
    track_content = request.getfixturevalue(track_content)
    starred = {card["id"] for card in track_content.cards if card["core"]}
    on_path = {card_id for week in track_content.core_path for card_id in week["card_ids"]}
    assert starred == on_path


def test_fraud_core_path_is_six_weeks_and_ignores_the_course_map(fraud_content):
    # the course map table also has rows that start with a number ("| 01 | Foundations | ...")
    assert [week["week"] for week in fraud_content.core_path] == [1, 2, 3, 4, 5, 6]
    assert fraud_content.core_path[0]["card_ids"][:3] == ["F-01", "F-02", "F-03"]
    assert fraud_content.core_path_note.startswith("about 6 weeks at 30 to 45 minutes a day")
    assert "every core deep dive" in fraud_content.core_path_note  # new in the version 3 file
    assert "E-08" in fraud_content.core_path_footnote


def test_core_path_is_found_by_its_header_not_by_the_first_table():
    text = (
        "| Module | Topic |\n|---|---|\n| 01 | Intro |\n\n"
        "| Week | Read these cards | Build |\n|---|---|---|\n| 1 | M-01 | Do it |\n\n"
        "# Part 1: ML Math\n"
    )
    weeks, _, _ = parse_core_path(text)
    assert weeks == [{"week": 1, "card_ids": ["M-01"], "build": "Do it"}]


def test_fraud_cards_are_grouped_by_part(fraud_content):
    assert [part["number"] for part in fraud_content.parts] == list(range(1, 9))
    assert [len(part["cards"]) for part in fraud_content.parts] == [4, 10, 5, 14, 7, 5, 5, 2]
    assert fraud_content.cards_by_id["F-10"]["part"] == "Fraud types and schemes"
    assert fraud_content.parts[5]["intro"].startswith("Laws change")


def test_projects_and_glossary_are_found_by_heading_text_not_part_number():
    text = make_text(GOOD_CARD).replace(
        "# Part 6: Your project ladder", "# Part 9: Your fraud project ladder"
    )
    text = text.replace("# Part 7: Glossary", "# Part 10: Glossary (powers the hover help)")
    text = text.replace(
        "# Part 10: Glossary (powers the hover help)",
        (
            "# Part 10: Glossary (powers the hover help)\n\n"
            "- **thing** {tech} — a word. e.g. this one\n"
        ),
    )
    content = Content(text)
    assert [term["id"] for term in content.terms] == ["ai:thing"]
    assert [part["number"] for part in split_parts(text)] == [1, 9, 10]


def test_fraud_projects_include_the_datasets_table_and_four_projects(fraud_content):
    assert [len(project["tasks"]) for project in fraud_content.projects] == [7, 4, 5, 4]
    assert [section["title"] for section in fraud_content.project_sections] == ["Datasets"]
    assert "| Dataset |" in fraud_content.project_sections[0]["body_md"]


def test_a_project_may_name_a_card_of_the_other_track(all_content):
    assistant = all_content.tracks["fraud"].projects[2]
    assert "E-08" in assistant["card_ids"] and "F-48" in assistant["card_ids"]


def test_card_ids_may_not_repeat_across_files():
    ai_text = make_text(GOOD_CARD)
    # a second "file" that reuses M-01 in the AI track's tracks mapping
    with pytest.raises(ContentError, match="M-01.*two content files"):
        AllContent({"ai": Content(ai_text), "again": Content(ai_text)})


def test_a_fraud_file_with_an_ai_card_is_rejected():
    with pytest.raises(ContentError, match="M-01"):
        Content(make_text(GOOD_CARD), "fraud")


def test_an_error_names_the_file(tmp_path):
    (tmp_path / "learning_content.md").write_text(make_text(GOOD_CARD), encoding="utf-8")
    broken = make_text(GOOD_CARD.replace("**Big idea:** A set is a collection.\n", ""))
    (tmp_path / "fraud_content.md").write_text(broken.replace("M-01", "F-01"), encoding="utf-8")
    with pytest.raises(ContentError, match=r"fraud_content\.md.*F-01.*Big idea"):
        load_content(tmp_path)


def test_a_core_path_card_must_exist_in_its_own_file():
    text = make_text(GOOD_CARD, core_path="| 1 | M-01, F-01 | Build |")
    with pytest.raises(ContentError, match="F-01"):
        Content(text)


# ---- glossary: one per track (spec section 4)


def test_term_ids_carry_the_track(all_content):
    assert all(term_id.startswith("ai:") for term_id in all_content.tracks["ai"].terms_by_id)
    assert all(term_id.startswith("fraud:") for term_id in all_content.tracks["fraud"].terms_by_id)


def test_shared_words_have_a_definition_in_each_track(all_content):
    ai, fraud = all_content.tracks["ai"], all_content.tracks["fraud"]
    shared = {t["term"].casefold() for t in ai.terms} & {t["term"].casefold() for t in fraud.terms}
    assert "precision" in shared and "baseline" in shared
    assert (
        ai.terms_by_id["ai:baseline"]["definition"]
        != fraud.terms_by_id["fraud:baseline"]["definition"]
    )


def test_a_fraud_card_never_uses_an_ai_definition_and_the_reverse(client_with_views):
    for card_id, views in client_with_views.card_views.items():
        used = set(re.findall(r'data-term="([^"]+)"', joined_html(views)))
        wanted_prefix = "fraud:" if card_id.startswith("F-") else "ai:"
        assert all(term_id.startswith(wanted_prefix) for term_id in used), card_id


def test_the_same_word_is_annotated_with_the_tracks_own_term(client_with_views):
    # "baseline" appears in cards of both tracks
    fraud_ids = {
        term_id
        for card_id, views in client_with_views.card_views.items()
        if card_id.startswith("F-")
        for term_id in re.findall(r'data-term="([^"]+)"', joined_html(views))
    }
    assert "fraud:baseline" in fraud_ids and "ai:baseline" not in fraud_ids


def test_every_fraud_card_is_valid_after_annotation(client_with_views):
    from html.parser import HTMLParser

    class Balanced(HTMLParser):
        def __init__(self):
            super().__init__()
            self.stack = []

        def handle_starttag(self, tag, attrs):
            if tag not in {"br", "hr", "img", "input"}:
                self.stack.append(tag)

        def handle_endtag(self, tag):
            assert self.stack and self.stack.pop() == tag

    for card_id, views in client_with_views.card_views.items():
        if card_id.startswith("F-"):
            checker = Balanced()
            checker.feed(joined_html(views))
            assert checker.stack == [], card_id


def test_nothing_is_wrapped_inside_code_in_a_fraud_card(client_with_views):
    for card_id, views in client_with_views.card_views.items():
        if card_id.startswith("F-"):
            for code in re.findall(r"<code>.*?</code>", joined_html(views), re.S):
                assert "<button" not in code, card_id


# ---- links between cards


def test_a_card_mentioned_in_text_becomes_a_link(client):
    assert '<a href="/card/F-10">F-10</a>' in client.get("/card/F-05").get_data(as_text=True)
    assert '<a href="/card/R-16">R-16</a>' in client.get("/card/M-11").get_data(as_text=True)


def test_the_fraud_core_path_note_links_to_ai_cards(client):
    client.get("/track/fraud")
    page = client.get("/path").get_data(as_text=True)
    assert '<a href="/card/E-08">E-08</a>' in page


# ---- the switch and the pages


def selected_track_in_header(page):
    return re.search(r"<a [^>]*aria-current=true[^>]*>(\w+)</a>", page)[1]


def test_the_ai_track_is_the_default_and_the_header_shows_both(client):
    page = client.get("/").get_data(as_text=True)
    assert selected_track_in_header(page) == "AI"
    assert "/track/fraud" in page and "/track/ai" in page


def test_switching_to_fraud_shows_the_fraud_home(client):
    assert client.get("/track/fraud").status_code == 302
    page = client.get("/").get_data(as_text=True)
    assert "Week 1 of 6" in page and "F-01" in page and "/card/F-01?via=path" in page


def test_an_unknown_track_is_404(client):
    assert client.get("/track/nope").status_code == 404


def test_every_fraud_card_page_loads(client, fraud_content):
    for card in fraud_content.cards:
        response = client.get(f"/card/{card['id']}")
        assert response.status_code == 200, card["id"]


def test_the_fraud_course_groups_cards_under_part_headings(client, fraud_content):
    page = client.get("/course/fraud").get_data(as_text=True)
    for part in fraud_content.parts:
        assert f"Part {part['number']}: {part['name']}" in page
        for card in part["cards"]:
            assert f"/card/{card['id']}" in page


def test_the_ai_course_pages_do_not_show_part_headings(client):
    page = client.get("/course/engineering").get_data(as_text=True)
    assert "Part 2:" not in page and "Building useful things on top of models." in page


def test_each_track_remembers_its_own_last_card(client):
    client.get("/card/E-09?via=path")
    client.get("/track/fraud")
    client.get("/card/F-06?via=path")
    fraud_home = client.get("/").get_data(as_text=True)
    assert "/card/F-06?via=path" in fraud_home and "Week 2 of 6" in fraud_home
    client.get("/track/ai")
    ai_home = client.get("/").get_data(as_text=True)
    assert "/card/E-09?via=path" in ai_home and "Week 2 of 8" in ai_home


def test_the_track_choice_is_stored(app, client):
    client.get("/track/fraud")
    again = app.test_client()
    assert "Week 1 of 6" in again.get("/").get_data(as_text=True)


def test_opening_a_card_of_the_other_track_moves_you_there(client):
    client.get("/card/E-09")
    client.get("/card/F-10")  # for example from a link in a project
    home = client.get("/").get_data(as_text=True)
    assert selected_track_in_header(home) == "Fraud"
    assert "/card/F-10" in home and "Week 1 of 6" in home


def sentence_from(core_path_note):
    """How the path page words the duration given in the file's heading."""
    return f"{core_path_note[0].upper()}{core_path_note[1:]}."


def test_path_glossary_and_projects_follow_the_track(client, fraud_content):
    client.get("/track/fraud")
    path = client.get("/path").get_data(as_text=True)
    assert sentence_from(fraud_content.core_path_note) in path and "F-01" in path
    assert "M-04" not in path
    glossary = client.get("/glossary").get_data(as_text=True)
    assert f"{len(fraud_content.terms)} terms" in glossary and "APP scam" in glossary
    assert "KV cache" not in glossary
    projects = client.get("/projects").get_data(as_text=True)
    assert "Mule network" in projects or "mule network" in projects
    assert "Ask-my-documents" not in projects
    client.get("/track/ai")
    assert "KV cache" in client.get("/glossary").get_data(as_text=True)
    assert "Ask-my-documents" in client.get("/projects").get_data(as_text=True)


def test_the_ai_path_says_eight_weeks_and_the_text_comes_from_the_file(client, content):
    page = client.get("/path").get_data(as_text=True)
    assert content.core_path_note.startswith("about 8 weeks at 45 to 60 minutes a day")
    assert sentence_from(content.core_path_note) in page


def test_fraud_projects_link_to_ai_cards_and_show_datasets(client):
    client.get("/track/fraud")
    page = client.get("/projects").get_data(as_text=True)
    assert "/card/E-08" in page and "/card/F-48" in page
    assert "Datasets" in page and "PaySim" in page


def test_fraud_project_ticks_are_saved_and_the_ai_ones_are_unaffected(client, all_content):
    fraud_task = all_content.tracks["fraud"].projects[0]["tasks"][0]["id"]
    ai_task = all_content.tracks["ai"].projects[0]["tasks"][0]["id"]
    assert fraud_task != ai_task
    assert post(client, "/api/task", {"task_id": fraud_task, "done": True}).status_code == 200
    client.get("/track/fraud")
    assert "1 of 7 done" in visible_text(client.get("/projects").get_data(as_text=True))
    client.get("/track/ai")
    assert "0 of 7 done" in visible_text(client.get("/projects").get_data(as_text=True))


# ---- progress and review


def test_progress_works_for_fraud_cards(client):
    assert post(client, "/api/progress", {"card_id": "F-10", "status": "known"}).status_code == 200
    client.get("/track/fraud")
    assert "Known" in client.get("/course/fraud").get_data(as_text=True)


def test_review_follows_the_track_and_the_other_is_mentioned(client):
    post(client, "/api/progress", {"card_id": "E-09", "status": "review"})
    post(client, "/api/progress", {"card_id": "F-10", "status": "review"})
    # nothing is due today: reviews wait a day. Make both due now.
    import app.db as database

    with database.connect(client.application.config["DATABASE"]) as connection:
        connection.execute("UPDATE progress SET due_at = '2000-01-01' WHERE status = 'review'")
    review_ai = client.get("/review").get_data(as_text=True)
    assert "E-09" in review_ai and "F-10" not in review_ai
    assert "1 more due in the Fraud track" in client.get("/").get_data(as_text=True)
    client.get("/track/fraud")
    review_fraud = client.get("/review").get_data(as_text=True)
    assert "F-10" in review_fraud and "E-09" not in review_fraud
    assert "1 more due in the AI track" in client.get("/").get_data(as_text=True)


def test_hiding_a_fraud_term_is_accepted_and_only_changes_fraud_cards(client):
    assert (
        post(client, "/api/hidden-term", {"term_id": "fraud:typology", "hidden": True}).status_code
        == 200
    )
    assert (
        post(client, "/api/hidden-term", {"term_id": "typology", "hidden": True}).status_code == 400
    )
    client.get("/track/fraud")
    card = client.get("/card/F-02").get_data(as_text=True)
    assert 'data-term="fraud:typology"' not in card


# ---- search


def search_page(client, query):
    return client.get("/search", query_string={"q": query}).get_data(as_text=True)


def test_search_follows_the_track_and_says_which(client):
    page = search_page(client, "synthetic identity")
    assert "Nothing found" in page and "AI track" in page
    assert "in the Fraud track" in page  # offers the other track
    client.get("/track/fraud")
    page = search_page(client, "synthetic identity")
    assert "in the Fraud track" in page and "/card/F-05" in page and 'data-track="fraud"' in page


def test_the_switch_link_from_an_empty_search_keeps_the_words(client):
    response = client.get("/track/fraud?q=synthetic+identity")
    assert response.headers["Location"].endswith("/search?q=synthetic+identity")


def test_a_lesson_code_finds_the_fraud_card_with_the_course_name(client):
    client.get("/track/fraud")
    page = search_page(client, "05.03")
    assert "/card/F-35" in page or "/card/F-" in page
    assert "Covers Fraud Management 05.03" in page


def test_a_lesson_code_in_the_ai_track_does_not_return_fraud_cards(client):
    page = search_page(client, "05.03")
    assert "/card/F-" not in page and "Covers" in page


def test_search_hits_are_in_the_right_track_only(client):
    assert "/card/F-" not in search_page(client, "liveness")
    client.get("/track/fraud")
    assert "/card/F-18" in search_page(client, "liveness")


# ---- the database (spec 2.3)


def old_database(path):
    """A database as version 1 left it."""
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE progress (card_id TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'new',
              review_step INTEGER NOT NULL DEFAULT 0, due_at TEXT, updated_at TEXT NOT NULL);
            CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE note (card_id TEXT PRIMARY KEY, body TEXT NOT NULL,
              updated_at TEXT NOT NULL);
            CREATE TABLE task (task_id TEXT PRIMARY KEY, done INTEGER NOT NULL,
              updated_at TEXT NOT NULL);
            CREATE VIRTUAL TABLE search USING fts5(ref, kind, title, body);
            INSERT INTO progress VALUES ('E-09', 'known', 0, NULL, '2026-12-01T10:00:00');
            INSERT INTO progress VALUES ('R-24', 'review', 1, '2026-12-20', '2026-12-02T10:00:00');
            INSERT INTO note VALUES ('E-09', 'my note', '2026-12-01T10:00:00');
            INSERT INTO task VALUES ('abc', 1, '2026-12-01T10:00:00');
            INSERT INTO state VALUES ('theme', 'light');
            INSERT INTO state VALUES ('last_card', 'R-24');
            INSERT INTO state VALUES ('last_via', 'path');
            INSERT INTO state VALUES ('hidden_terms', '["kl-divergence", "ai:span"]');
            INSERT INTO search VALUES ('E-09', 'card', 'old title', 'old body');
            """
        )


def test_a_version_1_database_keeps_progress_notes_and_ticks(tmp_path):
    path = tmp_path / "old.db"
    old_database(path)
    app = create_app({"DATABASE": path, "TESTING": True})
    with db.connect(path) as connection:
        assert db.get_progress(connection, "E-09")["status"] == "known"
        assert db.get_progress(connection, "R-24")["due_at"] == "2026-12-20"
        assert db.get_note(connection, "E-09") == "my note"
        assert "abc" in db.get_done_task_ids(connection)
        assert db.get_state(connection, "theme") == "light"
    assert app


def test_a_version_1_last_card_becomes_the_ai_tracks_last_card(tmp_path):
    path = tmp_path / "old.db"
    old_database(path)
    client = create_app({"DATABASE": path, "TESTING": True}).test_client()
    page = client.get("/").get_data(as_text=True)
    assert "/card/R-24?via=path" in page and "Continue" in page
    with db.connect(path) as connection:
        keys = {row["key"] for row in connection.execute("SELECT key FROM state")}
    assert "last_card:ai" in keys and "last_card" not in keys and "last_via" not in keys


def test_version_1_hidden_terms_get_the_ai_prefix(tmp_path):
    path = tmp_path / "old.db"
    old_database(path)
    create_app({"DATABASE": path, "TESTING": True})
    with db.connect(path) as connection:
        assert db.get_hidden_terms(connection) == ["ai:kl-divergence", "ai:span"]


def test_the_search_table_gets_a_track_column(tmp_path):
    path = tmp_path / "old.db"
    old_database(path)
    create_app({"DATABASE": path, "TESTING": True})
    with db.connect(path) as connection:
        columns = [row["name"] for row in connection.execute("PRAGMA table_info(search)")]
        assert columns == ["ref", "kind", "track", "title", "body"]
        tracks = {row["track"] for row in connection.execute("SELECT DISTINCT track FROM search")}
        assert tracks == {"ai", "fraud"}


def test_starting_twice_changes_nothing_more(tmp_path):
    path = tmp_path / "old.db"
    old_database(path)
    create_app({"DATABASE": path, "TESTING": True})
    create_app({"DATABASE": path, "TESTING": True})
    with db.connect(path) as connection:
        assert db.get_state(connection, "last_card:ai") == "R-24"
        assert db.get_hidden_terms(connection) == ["ai:kl-divergence", "ai:span"]
