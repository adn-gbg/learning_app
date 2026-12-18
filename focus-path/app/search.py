"""Full-text search over cards, their deep dives, lessons and glossary terms (SQLite FTS5)."""

import re
import sqlite3

from markupsafe import Markup, escape

from app.content import LESSON_COURSE_NAMES

HIT_START, HIT_END = "\x02", "\x03"  # markers around matched words in a snippet
RESULT_LIMIT = 30
DEEP_DIVE_ANCHOR = "deep-dive"


def rebuild_index(connection, all_content):
    """Fill the search table from every track. Runs at startup; the content stays in memory."""
    connection.execute("DELETE FROM search")
    rows = []
    for track_key, content in all_content.tracks.items():
        for card in content.cards:
            body = " ".join(
                [
                    card["big_idea"],
                    card["explanation_md"],
                    card["practice_md"],
                    card["math_md"],
                    card["check_question"],
                    card["check_answer"],
                ]
            )
            title = f"{card['id']} {card['title']}"
            rows.append((card["id"], "card", track_key, title, body))
            # The deep dive is a row of its own, so a hit can say where it was found.
            rows.append((card["id"], "deep", track_key, title, card["deep_md"]))
            for lesson in card["covers"]:
                course_name = LESSON_COURSE_NAMES[lesson["course"]]
                reference = f"{card['id']}|{lesson['course']}|{lesson['code']}"
                rows.append(
                    (
                        reference,
                        "lesson",
                        track_key,
                        lesson["title"],
                        f"{lesson['code']} {course_name}",
                    )
                )
        for term in content.terms:
            body = " ".join([*term["aliases"], term["definition"], term["example"]])
            rows.append((term["id"], "term", track_key, term["term"], body))
    connection.executemany(
        "INSERT INTO search (ref, kind, track, title, body) VALUES (?, ?, ?, ?, ?)", rows
    )
    connection.commit()


def to_match_query(text):
    """Quote every word so characters such as . - ( " cannot break the FTS5 syntax."""
    words = text.split()
    return " ".join('"' + word.replace('"', '""') + '"*' for word in words)


def search(connection, content, track_key, text):
    """Results in one track. Each hit says which track it is from."""
    match_query = to_match_query(text)
    if not match_query:
        return []
    try:
        rows = connection.execute(
            "SELECT ref, kind, track, title, snippet(search, 4, ?, ?, ' ... ', 14) AS excerpt "
            "FROM search WHERE search MATCH ? AND track = ? "
            "ORDER BY bm25(search, 5.0, 0.0, 0.0, 8.0, 1.0) LIMIT ?",
            (HIT_START, HIT_END, match_query, track_key, RESULT_LIMIT * 2),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    # A card found in both its short version and its deep dive is listed once, by its better hit.
    hits, cards_listed = [], set()
    for row in rows:
        if row["kind"] in ("card", "deep"):
            if row["ref"] in cards_listed:
                continue
            cards_listed.add(row["ref"])
        hits.append(describe_hit(row, content))
    return hits[:RESULT_LIMIT]


def describe_hit(row, content):
    track = row["track"]
    if row["kind"] == "card":
        card = content.cards_by_id[row["ref"]]
        return {
            "kind": "card",
            "card_id": card["id"],
            "title": card["title"],
            "track": track,
            "label": card["course"],
            "excerpt": highlight(row["excerpt"]),
        }
    if row["kind"] == "deep":
        card = content.cards_by_id[row["ref"]]
        return {
            "kind": "deep",
            "card_id": card["id"],
            "title": card["title"],
            "track": track,
            "label": f"{card['course']}, in the deep dive",
            "excerpt": highlight(row["excerpt"]),
            "anchor": DEEP_DIVE_ANCHOR,
        }
    if row["kind"] == "lesson":
        card_id, course, code = row["ref"].split("|")
        card = content.cards_by_id[card_id]
        return {
            "kind": "lesson",
            "card_id": card_id,
            "title": card["title"],
            "track": track,
            "label": f"Covers {LESSON_COURSE_NAMES[course]} {code}",
            "excerpt": Markup(escape(row["title"])),
        }
    term = content.terms_by_id[row["ref"]]
    return {
        "kind": "term",
        "track": track,
        "term_id": term["id"],
        "title": term["term"],
        "label": f"Glossary ({term['type']})",
        "excerpt": Markup(escape(term["definition"])),
    }


def highlight(snippet_text):
    """Escape the snippet, then turn the match markers into <mark>."""
    safe = str(escape(snippet_text))
    return Markup(safe.replace(HIT_START, "<mark>").replace(HIT_END, "</mark>"))


def looks_like_lesson_code(text):
    return re.fullmatch(r"[A-Za-z0-9]{2}[.-]\d\d", text.strip()) is not None
