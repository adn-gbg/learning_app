import pytest

from app import create_app
from app.content import task_id

ORIGIN = {"Origin": "http://localhost"}


@pytest.fixture()
def app(tmp_path):
    return create_app({"DATABASE": tmp_path / "test.db", "TESTING": True})


@pytest.fixture()
def client(app):
    return app.test_client()


def search(client, query):
    return client.get("/search", query_string={"q": query}).get_data(as_text=True)


# ---- projects parsing


def test_three_projects_with_their_tasks(content):
    assert [len(project["tasks"]) for project in content.projects] == [7, 6, 7]
    first = content.projects[0]
    assert first["title"].startswith("Project 1: Ask-my-documents agent")
    assert first["card_ids"][:3] == ["E-02", "E-04", "E-05"]
    assert first["done_when"].startswith("recall@5")


def test_the_other_sections_of_part_6_are_kept(content):
    titles = [section["title"] for section in content.project_sections]
    assert titles[0] == "Starting kit" and "When your attention slips" in titles


def test_task_ids_depend_on_the_words_not_the_position(content):
    first = content.projects[0]
    assert first["tasks"][0]["id"] == task_id(first["title"], first["tasks"][0]["text"])
    assert len({task["id"] for project in content.projects for task in project["tasks"]}) == 20


# ---- search


def test_a_lesson_code_finds_every_card_covering_it_labelled_with_the_course(client):
    page = search(client, "05.03")
    assert "/card/E-11" in page and "Covers AI Engineering 05.03" in page
    assert "/card/R-12" in page and "Covers AI Research 05.03" in page
    assert "/card/S-09" in page and "Covers System Design 05.03" in page


def test_a_lesson_title_finds_its_card(client):
    assert "/card/E-12" in search(client, "Work through a KV-cache allocation")


def test_words_in_the_card_text_are_found_and_highlighted(client):
    page = search(client, "reciprocal rank")
    assert "/card/E-05" in page and "<mark>" in page


def test_a_card_code_finds_the_card(client):
    assert "/card/E-09" in search(client, "E-09")


def test_glossary_terms_are_found(client):
    page = search(client, "HNSW")
    assert "/glossary#term-ai:hnsw" in page and "Glossary (tech)" in page


def test_prefixes_work_while_typing(client):
    assert "/card/E-09" in search(client, "attent")


@pytest.mark.parametrize(
    "query", ['"', "*", "(", "AND OR", "a-b.c", "'; DROP TABLE x; --", "^^", "NEAR("]
)
def test_odd_characters_never_break_search(client, query):
    assert client.get("/search", query_string={"q": query}).status_code == 200


def test_the_search_page_without_a_query_is_just_the_box(client):
    page = client.get("/search").get_data(as_text=True)
    assert 'type="search"' in page and "result" not in page.split("</form>")[1]


def test_nothing_found_says_so(client):
    assert "Nothing found" in search(client, "zzzqqqxxx")


# ---- projects page and ticks


def test_projects_page_lists_checklists(client, content):
    page = client.get("/projects").get_data(as_text=True)
    for task in content.projects[1]["tasks"]:
        assert task["id"] in page
    assert "0</span> of 7 done" in page


def test_ticks_are_saved_and_survive_a_restart(tmp_path, content):
    database = tmp_path / "ticks.db"
    first = create_app({"DATABASE": database, "TESTING": True}).test_client()
    task = content.projects[0]["tasks"][2]
    response = first.post("/api/task", json={"task_id": task["id"], "done": True}, headers=ORIGIN)
    assert response.status_code == 200
    second = create_app({"DATABASE": database, "TESTING": True}).test_client()
    page = second.get("/projects").get_data(as_text=True)
    assert "1</span> of 7 done" in page
    assert f'data-task-id="{task["id"]}" checked' in page


def test_unticking_works(client, content):
    task_id_ = content.projects[0]["tasks"][0]["id"]
    client.post("/api/task", json={"task_id": task_id_, "done": True}, headers=ORIGIN)
    client.post("/api/task", json={"task_id": task_id_, "done": False}, headers=ORIGIN)
    assert "0</span> of 7 done" in client.get("/projects").get_data(as_text=True)


@pytest.mark.parametrize(
    ("body", "headers", "status"),
    [
        ({"task_id": "nope", "done": True}, ORIGIN, 400),
        ({"task_id": "x", "done": "yes"}, ORIGIN, 400),
        ({"done": True}, ORIGIN, 400),
        ({"task_id": "x", "done": True}, {"Origin": "http://evil.example"}, 403),
    ],
)
def test_bad_task_posts_are_rejected(client, body, headers, status):
    assert client.post("/api/task", json=body, headers=headers).status_code == status


# ---- notes


def post_note(client, card_id, body, headers=ORIGIN):
    return client.post("/api/note", json={"card_id": card_id, "body": body}, headers=headers)


def test_a_note_is_saved_shown_again_and_survives_a_restart(tmp_path):
    database = tmp_path / "notes.db"
    first = create_app({"DATABASE": database, "TESTING": True}).test_client()
    assert post_note(first, "E-09", "Think of a meeting <b>room</b>").status_code == 200
    second = create_app({"DATABASE": database, "TESTING": True}).test_client()
    page = second.get("/card/E-09").get_data(as_text=True)
    assert "Think of a meeting &lt;b&gt;room&lt;/b&gt;" in page  # shown as text, not as HTML
    assert "My note (saved)" in page


def test_an_empty_note_removes_it(client):
    post_note(client, "E-09", "hello")
    post_note(client, "E-09", "   ")
    assert "My note (saved)" not in client.get("/card/E-09").get_data(as_text=True)


def test_note_length_is_capped_at_5000_characters(client):
    assert post_note(client, "E-09", "x" * 5000).status_code == 200
    assert post_note(client, "E-09", "x" * 5001).status_code == 400


@pytest.mark.parametrize(
    ("card_id", "body", "headers", "status"),
    [
        ("Z-99", "hi", ORIGIN, 400),
        ("E-09", 123, ORIGIN, 400),
        ("E-09", "hi", {"Origin": "http://evil.example"}, 403),
    ],
)
def test_bad_note_posts_are_rejected(client, card_id, body, headers, status):
    assert post_note(client, card_id, body, headers).status_code == status


def test_markdown_in_project_text_is_rendered_not_shown_raw(client):
    page = client.get("/projects").get_data(as_text=True)
    assert "**" not in page.split('<section class="list-page page">')[1]
    assert "<strong>before</strong>" in page
