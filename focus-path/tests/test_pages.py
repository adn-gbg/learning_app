import pytest
from markupsafe import escape

from app import create_app
from app.content import COURSES


@pytest.fixture()
def app(tmp_path):
    return create_app({"DATABASE": tmp_path / "test.db", "TESTING": True})


@pytest.fixture()
def client(app):
    return app.test_client()


def test_home_starts_at_the_first_core_path_card(client):
    page = client.get("/").get_data(as_text=True)
    assert "Week 1 of 8" in page
    assert "Start" in page and "M-04" in page
    assert "/card/M-04?via=path" in page


def test_every_card_page_loads(client, content):
    for card in content.cards:
        response = client.get(f"/card/{card['id']}")
        assert response.status_code == 200, card["id"]
        assert escape(card["title"]) in response.get_data(as_text=True)


def test_unknown_card_is_404(client):
    assert client.get("/card/X-99").status_code == 404
    assert client.get("/card/m-04").status_code == 404


def test_every_course_page_lists_its_cards(client, content):
    for letter, course in COURSES.items():
        page = client.get(f"/course/{course['key']}").get_data(as_text=True)
        for card in content.cards_of_course(letter):
            assert f"/card/{card['id']}" in page
    assert client.get("/course/nope").status_code == 404


def test_core_path_lists_all_weeks(client, content):
    page = client.get("/path").get_data(as_text=True)
    for week in content.core_path:
        assert f"Week {week['week']}" in page
        for card_id in week["card_ids"]:
            assert f"/card/{card_id}?via=path" in page


def test_continue_returns_to_the_last_card_seen(client):
    client.get("/card/E-09?via=path")
    page = client.get("/").get_data(as_text=True)
    assert "Continue" in page and "/card/E-09?via=path" in page
    assert "Week 2 of 8" in page


def test_continue_remembers_a_course_visit_too(client):
    client.get("/card/S-03")
    page = client.get("/").get_data(as_text=True)
    assert 'href="/card/S-03"' in page


def test_next_and_previous_follow_the_path_when_you_came_from_it(client):
    page = client.get("/card/E-01?via=path").get_data(as_text=True)
    assert "/card/E-06?via=path" in page  # next card on the path, skipping E-02 to E-05
    assert "Card 1 of 6 in week 2" in page


def test_next_and_previous_follow_the_course_otherwise(client):
    page = client.get("/card/E-01").get_data(as_text=True)
    assert 'href="/card/E-02"' in page
    assert "Card 1 of 19" in page


def test_last_card_of_a_course_points_back_to_the_course(client):
    page = client.get("/card/S-29").get_data(as_text=True)
    assert "Back to System Design" in page


def test_tables_scroll_inside_their_own_box(client):
    page = client.get("/card/E-11").get_data(as_text=True)
    assert '<div class="table-wrap wide"' in page and "</table>\n</div>" in page


def test_content_is_not_passed_through_as_raw_html(client):
    page = client.get("/card/M-02").get_data(as_text=True)
    allowed = ('<script type="module"', '<script type="application/json"')
    for allowed_start in allowed:
        page = page.replace(allowed_start, "")
    assert "<script" not in page


def test_security_headers(client):
    response = client.get("/")
    assert response.headers["Content-Security-Policy"] == "default-src 'self'"


def test_theme_setting_is_saved_and_used(client):
    post = client.post(
        "/api/setting",
        json={"key": "theme", "value": "dark"},
        headers={"Origin": "http://localhost"},
    )
    assert post.status_code == 200
    assert 'data-theme="dark"' in client.get("/").get_data(as_text=True)


@pytest.mark.parametrize(
    ("body", "headers", "status"),
    [
        ({"key": "theme", "value": "dark"}, {"Origin": "http://evil.example"}, 403),
        ({"key": "theme", "value": "dark"}, {}, 403),
        ({"key": "theme", "value": "purple"}, {"Origin": "http://localhost"}, 400),
        ({"key": "colour", "value": "dark"}, {"Origin": "http://localhost"}, 400),
        (["not", "an", "object"], {"Origin": "http://localhost"}, 400),
    ],
)
def test_bad_or_cross_origin_posts_are_rejected(client, body, headers, status):
    assert client.post("/api/setting", json=body, headers=headers).status_code == status


def test_post_that_is_not_json_is_rejected(client):
    response = client.post("/api/setting", data="key=theme", headers={"Origin": "http://localhost"})
    assert response.status_code == 400
