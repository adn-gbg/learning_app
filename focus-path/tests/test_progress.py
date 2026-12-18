from datetime import date, timedelta

import pytest

from app import create_app, db

TODAY = date(2026, 12, 16)
ORIGIN = {"Origin": "http://localhost"}


@pytest.fixture()
def connection(tmp_path):
    database_path = tmp_path / "progress.db"
    db.create_tables(database_path)
    connection = db.connect(database_path)
    yield connection
    connection.close()


def due_after(connection, card_id="E-01", today=TODAY):
    return db.save_status(connection, card_id, "review", today)["due_at"]


def test_a_card_nobody_touched_is_new(connection):
    assert db.get_progress(connection, "E-01") == {
        "status": "new",
        "review_step": 0,
        "due_at": None,
    }


def test_review_again_comes_back_after_1_3_7_then_21_days(connection):
    waits = []
    for _ in range(6):
        due = date.fromisoformat(due_after(connection))
        waits.append((due - TODAY).days)
    assert waits == [1, 3, 7, 21, 21, 21]


def test_got_it_clears_the_due_date_and_restarts_the_schedule(connection):
    due_after(connection)
    due_after(connection)
    saved = db.save_status(connection, "E-01", "known", TODAY)
    assert saved == {"status": "known", "review_step": 0, "due_at": None}
    assert (date.fromisoformat(due_after(connection)) - TODAY).days == 1


def test_reading_never_downgrades_a_rated_card(connection):
    db.save_status(connection, "E-01", "known", TODAY)
    assert db.save_status(connection, "E-01", "read", TODAY)["status"] == "known"
    db.save_status(connection, "E-02", "review", TODAY)
    assert db.save_status(connection, "E-02", "read", TODAY)["status"] == "review"
    assert db.save_status(connection, "E-03", "read", TODAY)["status"] == "read"


def test_due_cards_are_only_those_due_today_or_earlier_longest_waiting_first(connection):
    db.save_status(connection, "E-05", "review", TODAY - timedelta(days=3))  # due 2 days ago
    db.save_status(connection, "E-01", "review", TODAY - timedelta(days=1))  # due today
    db.save_status(connection, "E-02", "review", TODAY)  # due tomorrow
    db.save_status(connection, "E-03", "known", TODAY)
    assert db.get_due_card_ids(connection, TODAY) == ["E-05", "E-01"]


# ---- through the API


@pytest.fixture()
def app(tmp_path):
    return create_app({"DATABASE": tmp_path / "test.db", "TESTING": True})


@pytest.fixture()
def client(app):
    return app.test_client()


def rate(client, card_id, status):
    return client.post("/api/progress", json={"card_id": card_id, "status": status}, headers=ORIGIN)


def test_rating_is_saved_and_returned(client):
    response = rate(client, "E-09", "review")
    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "review"
    assert body["due_at"] == (date.today() + timedelta(days=1)).isoformat()


@pytest.mark.parametrize(
    ("body", "headers", "expected"),
    [
        ({"card_id": "E-09", "status": "perfect"}, ORIGIN, 400),
        ({"card_id": "Z-99", "status": "known"}, ORIGIN, 400),
        ({"status": "known"}, ORIGIN, 400),
        ({"card_id": "E-09", "status": "known"}, {"Origin": "http://evil.example"}, 403),
        ({"card_id": "E-09", "status": "known"}, {}, 403),
    ],
)
def test_bad_progress_posts_are_rejected(client, body, headers, expected):
    assert client.post("/api/progress", json=body, headers=headers).status_code == expected


def test_progress_survives_a_restart(tmp_path):
    database = tmp_path / "restart.db"
    first_run = create_app({"DATABASE": database, "TESTING": True})
    first = first_run.test_client()
    rate(first, "E-09", "review")
    first.get("/card/E-10?via=path")  # leave the app on E-10

    second = create_app({"DATABASE": database, "TESTING": True}).test_client()
    home = second.get("/").get_data(as_text=True)
    assert "Continue" in home and "/card/E-10?via=path" in home
    assert "To review" in second.get("/course/engineering").get_data(as_text=True)
    assert 'aria-pressed="true">Review again' in second.get("/card/E-09").get_data(as_text=True)


# ---- review queue


def make_due(app, card_id):
    """Pretend a Review again was pressed long ago, so the card is due now."""
    connection = db.connect(app.config["DATABASE"])
    db.save_status(connection, card_id, "review", date.today() - timedelta(days=5))
    connection.close()


def test_review_page_is_empty_at_first(client):
    page = client.get("/review").get_data(as_text=True)
    assert "Nothing to review today" in page


def test_due_cards_show_on_home_and_in_the_review_page(app, client):
    make_due(app, "E-09")
    make_due(app, "M-04")
    home = client.get("/").get_data(as_text=True)
    assert "2 cards due for review" in home
    review = client.get("/review").get_data(as_text=True)
    assert "/card/E-09?via=review" in review and "/card/M-04?via=review" in review


def test_next_in_review_goes_to_another_due_card_then_back_to_review(app, client):
    make_due(app, "M-04")
    make_due(app, "E-09")
    page = client.get("/card/M-04?via=review").get_data(as_text=True)
    assert "/card/E-09?via=review" in page
    rate(client, "E-09", "known")
    page = client.get("/card/M-04?via=review").get_data(as_text=True)
    assert "Back to review" in page


def test_status_tags_show_on_the_path_page(client):
    rate(client, "M-04", "known")
    page = client.get("/path").get_data(as_text=True)
    assert "Known" in page
