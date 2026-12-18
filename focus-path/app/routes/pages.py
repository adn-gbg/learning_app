"""The pages: home, courses, cards, core path. Most follow the track the learner is in."""

from flask import Blueprint, abort, current_app, redirect, render_template, request, url_for

from app import db, search, tracks
from app.annotate import link_card_references
from app.content import COURSE_LETTER_BY_KEY, COURSES, TRACK_KEY_BY_LETTER, TRACKS
from app.navigation import PATH_VIA, REVIEW_VIA, current_week, navigation_for
from app.render import annotate_card_views
from app.widgets import WIDGET_SLUGS

blueprint = Blueprint("pages", __name__)


@blueprint.app_template_global()
def card_url(card_id, via=None):
    if via:
        return url_for("pages.card", card_id=card_id, via=via)
    return url_for("pages.card", card_id=card_id)


@blueprint.get("/track/<key>")
def switch_track(key):
    """Change track, then go home (or back to a search with the same words)."""
    if key not in TRACKS:
        abort(404)
    tracks.use_track(db.get_connection(), key)
    query = request.args.get("q", "").strip()
    if query:
        return redirect(url_for("pages.search_page", q=query))
    return redirect(url_for("pages.home"))


@blueprint.get("/")
def home():
    connection = db.get_connection()
    track_key = tracks.current_track_key(connection)
    content = current_app.content.tracks[track_key]
    last_card_id = db.get_state(connection, f"last_card:{track_key}")
    if last_card_id in content.cards_by_id:
        continue_card = content.cards_by_id[last_card_id]
        continue_via = db.get_state(connection, f"last_via:{track_key}") or None
        has_started = True
    else:
        continue_card = content.cards_by_id[content.core_path[0]["card_ids"][0]]
        continue_via = PATH_VIA
        has_started = False
    week = current_week(content, continue_card["id"])
    other_track_due = [
        {"name": track["name"], "key": key, "count": len(tracks.due_card_ids(connection, key))}
        for key, track in TRACKS.items()
        if key != track_key
    ]
    return render_template(
        "home.html",
        statuses=db.get_all_statuses(connection),
        due_count=len(tracks.due_card_ids(connection, track_key)),
        other_track_due=[item for item in other_track_due if item["count"]],
        continue_card=continue_card,
        continue_via=continue_via,
        has_started=has_started,
        week=week,
        week_count=len(content.core_path),
        week_cards=[content.cards_by_id[card_id] for card_id in week["card_ids"]],
        courses=content.courses(),
    )


@blueprint.get("/course/<key>")
def course(key):
    letter = COURSE_LETTER_BY_KEY.get(key)
    if letter is None:
        abort(404)
    connection = db.get_connection()
    track_key = TRACK_KEY_BY_LETTER[letter]
    tracks.use_track(connection, track_key)
    content = current_app.content.tracks[track_key]
    return render_template(
        "course.html",
        course_name=COURSES[letter]["name"],
        parts=content.parts_of_course(letter),
        statuses=db.get_all_statuses(connection),
    )


@blueprint.get("/card/<card_id>")
def card(card_id):
    if card_id not in current_app.content.cards_by_id:
        abort(404)
    connection = db.get_connection()
    track_key = current_app.content.track_of_card(card_id)
    content = current_app.content.tracks[track_key]
    tracks.use_track(connection, track_key)  # opening a card from the other track moves you there
    due_ids = tracks.due_card_ids(connection, track_key)
    navigation = navigation_for(content, card_id, request.args.get("via"), due_ids)
    if request.method == "GET":
        db.set_state(connection, f"last_card:{track_key}", card_id)
        db.set_state(connection, f"last_via:{track_key}", navigation["via"] or "")
    views, terms = views_for_card(card_id)
    return render_template(
        "card.html",
        card=content.cards_by_id[card_id],
        course_key=COURSES[card_id[0]]["key"],
        views=views,
        navigation=navigation,
        progress=db.get_progress(connection, card_id),
        note=db.get_note(connection, card_id),
        widget_slug=WIDGET_SLUGS.get(card_id),
        note_max_length=db.NOTE_MAX_LENGTH,
        term_data={
            term["id"]: {
                "term": term["term"],
                "type": term["type"],
                "definition": term["definition"],
                "example": term["example"],
                "url": url_for("pages.glossary") + "#term-" + term["id"],
            }
            for term in terms
        },
    )


def views_for_card(card_id):
    """The card's HTML and the glossary terms in it, honouring the learner's term settings."""
    connection = db.get_connection()
    if not db.terms_are_on(connection):
        return current_app.plain_card_views[card_id], []
    hidden = set(db.get_hidden_terms(connection))
    terms_in_card = current_app.card_terms[card_id]
    if not hidden & {term["id"] for term in terms_in_card}:
        return current_app.card_views[card_id], terms_in_card
    track_content = current_app.content.content_of_card(card_id)
    return annotate_card_views(
        card_id,
        current_app.plain_card_views[card_id],
        track_content.matcher,
        track_content.terms_by_id,
        hidden_term_ids=hidden,
    )


@blueprint.get("/review")
def review():
    connection = db.get_connection()
    content = tracks.current_content()
    due_ids = tracks.due_card_ids(connection, content.track["key"])
    return render_template(
        "review.html",
        due_cards=[content.cards_by_id[card_id] for card_id in due_ids],
        review_via=REVIEW_VIA,
    )


@blueprint.get("/search")
def search_page():
    connection = db.get_connection()
    query = request.args.get("q", "").strip()
    track_key = tracks.current_track_key(connection)
    results, other_track_hits = [], []
    if query:
        results = search.search(connection, current_app.content, track_key, query)
        if not results:  # offer the other track only when this one found nothing
            for key, track in TRACKS.items():
                found = search.search(connection, current_app.content, key, query)
                if key != track_key and found:
                    other_track_hits.append(
                        {"key": key, "name": track["name"], "count": len(found)}
                    )
    return render_template(
        "search.html", query=query, results=results, other_track_hits=other_track_hits
    )


@blueprint.get("/projects")
def projects():
    content = tracks.current_content()
    all_cards = current_app.content.cards_by_id  # a project may use cards of the other track
    markdown = current_app.markdown
    done_task_ids = db.get_done_task_ids(db.get_connection())
    project_views = [
        {
            "title": project["title"],
            "goal": markdown.renderInline(project["goal"] or ""),
            "done_when": markdown.renderInline(project["done_when"] or ""),
            "if_stuck": markdown.renderInline(project["if_stuck"] or ""),
            "cards": [all_cards[card_id] for card_id in project["card_ids"]],
            "tasks": [
                {
                    "id": task["id"],
                    "html": markdown.renderInline(task["text"]),
                    "done": task["id"] in done_task_ids,
                }
                for task in project["tasks"]
            ],
        }
        for project in content.projects
    ]
    sections = [
        {"title": section["title"], "html": markdown.render(section["body_md"])}
        for section in content.project_sections
    ]
    return render_template(
        "projects.html",
        intro=markdown.renderInline(content.projects_intro),
        projects=project_views,
        sections=sections,
    )


@blueprint.get("/glossary")
def glossary():
    kind = request.args.get("type")
    terms = [t for t in tracks.current_content().terms if kind in (None, t["type"])]
    return render_template("glossary.html", terms=terms, kind=kind)


@blueprint.get("/path")
def path():
    connection = db.get_connection()
    content = tracks.current_content()
    weeks = [
        {
            "week": week["week"],
            "build": week["build"],
            "cards": [content.cards_by_id[card_id] for card_id in week["card_ids"]],
        }
        for week in content.core_path
    ]
    last_card_id = db.get_state(connection, f"last_card:{content.track['key']}")
    return render_template(
        "path.html",
        statuses=db.get_all_statuses(connection),
        weeks=weeks,
        note=link_card_references(
            current_app.markdown.renderInline(content.core_path_footnote),
            current_app.content.cards_by_id,
        ),
        duration=content.core_path_note,
        current_week_number=current_week(content, last_card_id)["week"],
    )


@blueprint.app_errorhandler(404)
def not_found(_error):
    return render_template("not_found.html"), 404
