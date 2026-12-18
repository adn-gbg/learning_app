"""Focus Path: a small local app for learning AI engineering, research, ops and fraud."""

import json
from contextlib import closing
from pathlib import Path

from flask import Flask, request

from app import db, search, tracks
from app.content import COURSE_LETTER_BY_KEY, TRACKS, load_content
from app.navigation import sidebar_groups
from app.render import annotate_card_views, build_card_views, make_markdown
from app.settings import DEFAULT_FONT_SIZE, FONT_SIZES

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONTENT_SECURITY_POLICY = "default-src 'self'"


def create_app(test_config=None):
    app = Flask(__name__)
    app.config["CONTENT_DIR"] = PROJECT_ROOT / "content"
    app.config["DATABASE"] = PROJECT_ROOT / "progress.db"
    if test_config:
        app.config.update(test_config)

    app.content = load_content(app.config["CONTENT_DIR"])
    markdown = make_markdown()
    # Rendered once at startup. "plain" has no glossary buttons (for the "I know these"
    # switch); "card_views" has them, and card_terms says which terms each card uses.
    # Each card is annotated with the glossary of its own track only.
    app.plain_card_views, app.card_views, app.card_terms = {}, {}, {}
    for track_content in app.content.tracks.values():
        for card in track_content.cards:
            plain_views = build_card_views(card, markdown, app.content.cards_by_id)
            app.plain_card_views[card["id"]] = plain_views
            app.card_views[card["id"]], app.card_terms[card["id"]] = annotate_card_views(
                card["id"], plain_views, track_content.matcher, track_content.terms_by_id
            )
    app.markdown = markdown
    db.create_tables(app.config["DATABASE"])
    with closing(db.connect(app.config["DATABASE"])) as connection:
        search.rebuild_index(connection, app.content)
    app.teardown_appcontext(db.close_connection)

    from app.routes import api, pages

    app.register_blueprint(pages.blueprint)
    app.register_blueprint(api.blueprint)

    @app.context_processor
    def page_settings():
        connection = db.get_connection()
        connection_track = tracks.current_track_key(connection)
        return {
            "track": connection_track,
            "track_name": TRACKS[connection_track]["name"],
            "tracks": list(TRACKS.values()),
            "theme": db.get_state(connection, "theme", "auto"),
            "font": db.get_state(connection, "font", "standard"),
            "focus": db.get_state(connection, "focus", "off"),
            "font_size": db.get_state(connection, "font_size", DEFAULT_FONT_SIZE),
            "font_sizes": FONT_SIZES,
            "sidebar_state": db.get_state(connection, "sidebar", "open"),
            "deep_open": db.get_state(connection, "deep_open", "off") == "on",
            "terms_on": db.terms_are_on(connection),
            "hidden_term_count": len(db.get_hidden_terms(connection)),
            "sidebar": sidebar_for_this_page(connection, connection_track),
        }

    def sidebar_for_this_page(connection, track_key):
        """The sidebar groups for the current track, with the current card marked."""
        content = app.content.tracks[track_key]
        view_args = request.view_args or {}
        card_id = view_args.get("card_id")
        if card_id not in content.cards_by_id:
            card_id = None
        open_card_id = card_id
        if card_id is None:  # not a card page: open the group you were last in
            last_card_id = db.get_state(connection, f"last_card:{track_key}")
            open_card_id = last_card_id if last_card_id in content.cards_by_id else None
            letter = COURSE_LETTER_BY_KEY.get(view_args.get("key"))
            course_parts = content.parts_of_course(letter) if letter else []
            if request.endpoint == "pages.course" and len(course_parts) == 1:
                open_card_id = course_parts[0]["cards"][0]["id"]  # a one-group course opens
        return {
            "groups": sidebar_groups(
                content,
                db.get_all_statuses(connection),
                card_id,
                open_card_id,
                set(json.loads(db.get_state(connection, "sidebar_groups", "[]"))),
            ),
            "due_count": len(tracks.due_card_ids(connection, track_key)),
        }

    @app.after_request
    def add_security_headers(response):
        response.headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    return app
