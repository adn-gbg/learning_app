"""JSON endpoints. Every POST must be JSON from this app's own origin."""

import json
from datetime import date

from flask import Blueprint, current_app, jsonify, request

from app import db
from app.navigation import sidebar_group_keys
from app.settings import FONT_SIZES

blueprint = Blueprint("api", __name__, url_prefix="/api")

SETTING_CHOICES = {
    "theme": {"auto", "light", "dark"},
    "terms": {"on", "off"},
    "font": {"standard", "readable"},
    "focus": {"on", "off"},
    "font_size": set(FONT_SIZES),
    "sidebar": {"open", "closed"},
    "deep_open": {"on", "off"},
}


def error(message, status):
    return jsonify({"error": message}), status


@blueprint.before_request
def only_same_origin_json():
    if request.method != "POST":
        return None
    if request.headers.get("Origin") != request.host_url.rstrip("/"):
        return error("Requests must come from this app's own page", 403)
    if not request.is_json:
        return error("Send JSON", 400)
    return None


@blueprint.post("/setting")
def save_setting():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return error("Body must be a JSON object", 400)
    key, value = data.get("key"), data.get("value")
    if key not in SETTING_CHOICES:
        return error(f"Unknown setting: {key}", 400)
    if value not in SETTING_CHOICES[key]:
        return error(f"Unknown value for {key}: {value}", 400)
    db.set_state(db.get_connection(), key, value)
    return jsonify({"key": key, "value": value})


@blueprint.post("/sidebar-group")
def open_or_close_sidebar_group():
    """Remember that the learner opened (or closed) one group of cards in the sidebar."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("open"), bool):
        return error("Send {group, open}", 400)
    if data.get("group") not in sidebar_group_keys(current_app.content):
        return error(f"Unknown group: {data.get('group')}", 400)
    connection = db.get_connection()
    opened = set(json.loads(db.get_state(connection, "sidebar_groups", "[]")))
    opened.add(data["group"]) if data["open"] else opened.discard(data["group"])
    db.set_state(connection, "sidebar_groups", json.dumps(sorted(opened)))
    return jsonify({"sidebar_groups": sorted(opened)})


@blueprint.post("/hidden-term")
def hide_or_show_term():
    """Stop (or resume) underlining one glossary term. term_id null with hidden false resets all."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("hidden"), bool):
        return error("Send {term_id, hidden}", 400)
    connection = db.get_connection()
    term_id = data.get("term_id")
    if term_id is None and data["hidden"] is False:
        db.set_hidden_terms(connection, [])
        return jsonify({"hidden_terms": []})
    if term_id not in current_app.content.terms_by_id:
        return error(f"Unknown term: {term_id}", 400)
    hidden = set(db.get_hidden_terms(connection))
    hidden.add(term_id) if data["hidden"] else hidden.discard(term_id)
    db.set_hidden_terms(connection, hidden)
    return jsonify({"hidden_terms": sorted(hidden)})


@blueprint.post("/progress")
def save_progress():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return error("Body must be a JSON object", 400)
    card_id, status = data.get("card_id"), data.get("status")
    if card_id not in current_app.content.cards_by_id:
        return error(f"Unknown card: {card_id}", 400)
    if status not in db.CARD_STATUSES:
        return error(f"Unknown status: {status}", 400)
    saved = db.save_status(db.get_connection(), card_id, status, date.today())
    return jsonify({"card_id": card_id, **saved})


@blueprint.post("/note")
def save_note():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return error("Body must be a JSON object", 400)
    card_id, body = data.get("card_id"), data.get("body")
    if card_id not in current_app.content.cards_by_id:
        return error(f"Unknown card: {card_id}", 400)
    if not isinstance(body, str):
        return error("body must be text", 400)
    if len(body) > db.NOTE_MAX_LENGTH:
        return error(f"A note can be at most {db.NOTE_MAX_LENGTH} characters", 400)
    db.save_note(db.get_connection(), card_id, body)
    return jsonify({"card_id": card_id, "length": len(body)})


@blueprint.post("/task")
def save_task():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("done"), bool):
        return error("Send {task_id, done}", 400)
    if data.get("task_id") not in current_app.content.task_ids:
        return error(f"Unknown task: {data.get('task_id')}", 400)
    db.save_task(db.get_connection(), data["task_id"], data["done"])
    return jsonify({"task_id": data["task_id"], "done": data["done"]})
