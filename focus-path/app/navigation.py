"""Where a card sits in a reading order, and what Previous and Next mean there.

A card can be reached from the core path (week by week) or from its course.
Next and Previous follow the order the learner came in by.
"""

from app.content import COURSES

PATH_VIA = "path"
REVIEW_VIA = "review"


def core_path_card_ids(content):
    return [card_id for week in content.core_path for card_id in week["card_ids"]]


def navigation_for(content, card_id, via, due_ids=()):
    """Previous, next and the position text for one card.

    content is the track the card belongs to. due_ids are the cards of that track due for
    review today; they give the order in review mode.
    """
    if via == REVIEW_VIA:
        others_due = [due_id for due_id in due_ids if due_id != card_id]
        review_page = {"endpoint": "pages.review", "args": {}}
        return {
            "via": via,
            "previous_id": None,
            "next_id": others_due[0] if others_due else None,
            "position": 1,
            "total": len(others_due) + 1,
            "group_name": "Review",
            "end": {"label": "Back to review", **review_page},
            "top_link": {"label": "Review", **review_page},
        }
    week = content.week_of_card(card_id)
    if via == PATH_VIA and week:
        ordered_ids = core_path_card_ids(content)
        group_ids = week["card_ids"]
        group_name = f"Week {week['week']}"
        end = {"label": "Back to the core path", "endpoint": "pages.path", "args": {}}
        top_link = {"label": "Core path", "endpoint": "pages.path", "args": {}}
    else:
        via = None
        letter = card_id[0]
        ordered_ids = [card["id"] for card in content.cards_of_course(letter)]
        part = content.part_of_card(card_id)
        group_ids = [card["id"] for card in part["cards"]]
        group_name = part["short_name"]
        course_name = content.cards_by_id[card_id]["course"]
        course_args = {"key": COURSES[letter]["key"]}
        end = {"label": f"Back to {course_name}", "endpoint": "pages.course", "args": course_args}
        top_link = {"label": course_name, "endpoint": "pages.course", "args": course_args}

    index = ordered_ids.index(card_id)
    return {
        "via": via,
        "previous_id": ordered_ids[index - 1] if index > 0 else None,
        "next_id": ordered_ids[index + 1] if index + 1 < len(ordered_ids) else None,
        "position": group_ids.index(card_id) + 1,
        "total": len(group_ids),
        "group_name": group_name,
        "end": end,
        "top_link": top_link,
    }


def sidebar_groups(content, statuses, current_card_id, open_card_id, open_group_keys):
    """The cards of one track as collapsible groups for the left sidebar.

    The current card (if any) is boxed. A group is open when it holds the current card, when
    it holds open_card_id (where the learner was last, or the course being viewed), or when
    the learner opened it earlier (open_group_keys). Done means "known".
    """
    track_key = content.track["key"]
    groups = []
    for part in content.parts:
        key = f"{track_key}:{part['number']}"
        cards = [
            {
                "id": card["id"],
                "title": card["title"],
                "core": card["core"],
                "status": statuses.get(card["id"], "new"),
                "current": card["id"] == current_card_id,
            }
            for card in part["cards"]
        ]
        holds_current = any(card["current"] for card in cards)
        holds_open_card = any(card["id"] == open_card_id for card in cards)
        groups.append(
            {
                "key": key,
                "number": part["number"],
                "name": part["short_name"],
                "cards": cards,
                "done": sum(card["status"] == "known" for card in cards),
                "total": len(cards),
                "holds_current": holds_current,
                "open": holds_current or holds_open_card or key in open_group_keys,
            }
        )
    return groups


def sidebar_group_keys(all_content):
    return {
        f"{track_key}:{part['number']}"
        for track_key, content in all_content.tracks.items()
        for part in content.parts
    }


def current_week(content, last_card_id):
    """The week to show on the home page: the week of the last card, else week 1."""
    return content.week_of_card(last_card_id) or content.core_path[0]
