"""Helpers for tests that look at the HTML kept for a card (short version and deep dive)."""


def deep_pieces(deep):
    """Every piece of HTML in a card's deep dive: section text, quiz questions and answers."""
    for section in deep["sections"]:
        if "html" in section:
            yield section["html"]
        else:
            for item in section["quiz"]:
                yield item["question"]
                yield item["answer"]


def short_pieces(views):
    return [html for part, html in views.items() if part != "deep"]


def html_pieces(views):
    """All HTML pieces of a card, short version first."""
    return [*short_pieces(views), *deep_pieces(views["deep"])]


def joined_html(views):
    return " ".join(html_pieces(views))
