"""SQLite storage: settings and the learner's last position now, progress and notes later."""

import json
import sqlite3
from datetime import datetime, timedelta

from flask import current_app, g

from app.content import DEFAULT_TRACK

SCHEMA = """
CREATE TABLE IF NOT EXISTS progress (
    card_id TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'new',
    review_step INTEGER NOT NULL DEFAULT 0,
    due_at TEXT,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS note (
    card_id TEXT PRIMARY KEY,
    body TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS task (
    task_id TEXT PRIMARY KEY,
    done INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(ref, kind, track UNINDEXED, title, body);
"""


def connect(database_path):
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    return connection


def create_tables(database_path):
    with connect(database_path) as connection:
        migrate_search_table(connection)
        connection.executescript(SCHEMA)
        migrate_state_to_tracks(connection)


def migrate_search_table(connection):
    """The first version's search table has no track column. It is rebuilt at startup anyway."""
    columns = [row["name"] for row in connection.execute("PRAGMA table_info(search)")]
    if columns and "track" not in columns:
        connection.execute("DROP TABLE search")


def migrate_state_to_tracks(connection):
    """Version 1 kept one 'last_card'. It belonged to the AI track.

    Progress, notes and ticks are not touched. Hidden glossary terms get the track prefix.
    """
    for old_key in ("last_card", "last_via"):
        new_key = f"{old_key}:{DEFAULT_TRACK}"
        already_moved = connection.execute(
            "SELECT 1 FROM state WHERE key = ?", (new_key,)
        ).fetchone()
        if already_moved:
            connection.execute("DELETE FROM state WHERE key = ?", (old_key,))
        else:
            connection.execute("UPDATE state SET key = ? WHERE key = ?", (new_key, old_key))
    hidden = json.loads(get_state(connection, "hidden_terms", "[]"))
    if any(":" not in term_id for term_id in hidden):
        prefixed = [t if ":" in t else f"{DEFAULT_TRACK}:{t}" for t in hidden]
        set_state(connection, "hidden_terms", json.dumps(sorted(set(prefixed))))
    connection.commit()


def get_state(connection, key, default=None):
    row = connection.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_state(connection, key, value):
    connection.execute(
        "INSERT INTO state (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
    connection.commit()


def terms_are_on(connection):
    return get_state(connection, "terms", "on") == "on"


def get_hidden_terms(connection):
    """Ids of glossary terms the learner asked not to be underlined."""
    return json.loads(get_state(connection, "hidden_terms", "[]"))


def set_hidden_terms(connection, term_ids):
    set_state(connection, "hidden_terms", json.dumps(sorted(set(term_ids))))


# ---------------------------------------------------------------- progress

CARD_STATUSES = {"new", "read", "review", "known"}
REVIEW_INTERVAL_DAYS = [1, 3, 7, 21]  # each "Review again" waits longer, up to 21 days


def get_progress(connection, card_id):
    row = connection.execute(
        "SELECT status, review_step, due_at FROM progress WHERE card_id = ?", (card_id,)
    ).fetchone()
    if row is None:
        return {"status": "new", "review_step": 0, "due_at": None}
    return dict(row)


def get_all_statuses(connection):
    rows = connection.execute("SELECT card_id, status FROM progress").fetchall()
    return {row["card_id"]: row["status"] for row in rows}


def save_status(connection, card_id, status, today):
    """Record how the learner rated a card. Returns the saved progress.

    read: only moves a new card to read, never downgrades review or known.
    known ("Got it"): clears the review date.
    review ("Review again"): due in 1, then 3, 7, 21 days on repeats.
    """
    current = get_progress(connection, card_id)
    if status == "read" and current["status"] != "new":
        return current
    review_step, due_at = 0, None
    if status == "review":
        step = current["review_step"]
        days = REVIEW_INTERVAL_DAYS[min(step, len(REVIEW_INTERVAL_DAYS) - 1)]
        due_at = (today + timedelta(days=days)).isoformat()
        review_step = step + 1
    connection.execute(
        "INSERT INTO progress (card_id, status, review_step, due_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?) ON CONFLICT(card_id) DO UPDATE SET status = excluded.status, "
        "review_step = excluded.review_step, due_at = excluded.due_at, "
        "updated_at = excluded.updated_at",
        (card_id, status, review_step, due_at, datetime.now().isoformat(timespec="seconds")),
    )
    connection.commit()
    return get_progress(connection, card_id)


def get_due_card_ids(connection, today):
    """Cards to review today, the longest-waiting first."""
    rows = connection.execute(
        "SELECT card_id FROM progress WHERE status = 'review' AND due_at <= ? "
        "ORDER BY due_at, card_id",
        (today.isoformat(),),
    ).fetchall()
    return [row["card_id"] for row in rows]


# ---------------------------------------------------------------- notes and project tasks

NOTE_MAX_LENGTH = 5000


def get_note(connection, card_id):
    row = connection.execute("SELECT body FROM note WHERE card_id = ?", (card_id,)).fetchone()
    return row["body"] if row else ""


def save_note(connection, card_id, body):
    """An empty note removes the row."""
    if body.strip() == "":
        connection.execute("DELETE FROM note WHERE card_id = ?", (card_id,))
    else:
        connection.execute(
            "INSERT INTO note (card_id, body, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(card_id) DO UPDATE SET body = excluded.body, "
            "updated_at = excluded.updated_at",
            (card_id, body, datetime.now().isoformat(timespec="seconds")),
        )
    connection.commit()


def get_done_task_ids(connection):
    rows = connection.execute("SELECT task_id FROM task WHERE done = 1").fetchall()
    return {row["task_id"] for row in rows}


def save_task(connection, task_id, done):
    connection.execute(
        "INSERT INTO task (task_id, done, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT(task_id) DO UPDATE SET done = excluded.done, updated_at = excluded.updated_at",
        (task_id, int(done), datetime.now().isoformat(timespec="seconds")),
    )
    connection.commit()


# One connection per request, closed when the request ends.


def get_connection():
    if "db" not in g:
        g.db = connect(current_app.config["DATABASE"])
    return g.db


def close_connection(_error=None):
    connection = g.pop("db", None)
    if connection is not None:
        connection.close()
