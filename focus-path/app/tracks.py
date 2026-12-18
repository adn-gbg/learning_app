"""Which track the learner is in. The choice is stored, and so is the last card of each track."""

from datetime import date

from flask import current_app

from app import db
from app.content import DEFAULT_TRACK, TRACKS


def current_track_key(connection):
    key = db.get_state(connection, "track", DEFAULT_TRACK)
    return key if key in TRACKS else DEFAULT_TRACK


def current_content():
    """The content of the track the learner is in."""
    return current_app.content.tracks[current_track_key(db.get_connection())]


def use_track(connection, track_key):
    if current_track_key(connection) != track_key:
        db.set_state(connection, "track", track_key)


def due_card_ids(connection, track_key):
    """Cards due for review today in one track."""
    content = current_app.content
    return [
        card_id
        for card_id in db.get_due_card_ids(connection, date.today())
        if content.track_of_card(card_id) == track_key
    ]
