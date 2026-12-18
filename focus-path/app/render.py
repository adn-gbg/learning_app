"""Turn card markdown into HTML. Raw HTML in the content is never passed through."""

import re
from html import escape

from markdown_it import MarkdownIt

from app.annotate import annotate_html, link_card_references
from app.content import CHECK_YOURSELF

READ_FOR_THIS_CARD = "Read for this card"


def make_markdown():
    markdown = MarkdownIt("commonmark", {"html": False}).enable("table")

    # Wide tables scroll inside their own box instead of widening the page.
    def table_open(self, tokens, index, options, env):
        return '<div class="table-wrap wide" tabindex="0" role="region" aria-label="Table">\n' + (
            self.renderToken(tokens, index, options, env)
        )

    def table_close(self, tokens, index, options, env):
        return self.renderToken(tokens, index, options, env) + "</div>\n"

    # A code block gets a Copy button. The page script colours it; the text stays as written.
    def fence(self, tokens, index, options, env):
        token = tokens[index]
        language = token.info.strip().split(" ")[0]
        if not re.fullmatch(r"[\w+-]+", language):
            language = "text"
        return (
            '<div class="code-block wide">'
            f'<div class="code-bar"><span class="code-language">{escape(language)}</span>'
            '<button type="button" class="copy-button">Copy</button></div>'
            f'<pre tabindex="0" role="region" aria-label="{escape(language)} code">'
            f'<code class="language-{escape(language)}">{escape(token.content)}</code></pre>'
            "</div>\n"
        )

    # Links in a card's reading list open in a new tab.
    def link_open(self, tokens, index, options, env):
        if env.get("external_links"):
            tokens[index].attrSet("target", "_blank")
            tokens[index].attrSet("rel", "noopener noreferrer")
        return self.renderToken(tokens, index, options, env)

    markdown.add_render_rule("table_open", table_open)
    markdown.add_render_rule("table_close", table_close)
    markdown.add_render_rule("fence", fence)
    markdown.add_render_rule("link_open", link_open)
    return markdown


def slugify(title):
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def build_card_views(card, markdown, known_card_ids=()):
    """HTML for each part of one card, in the order the page shows them.

    A mention of another card (F-10, E-08) becomes a link, also across tracks.
    The deep dive is a second layer: its sections, and its quiz kept apart so the
    answers stay hidden.
    """
    views = {
        "big_idea": markdown.renderInline(card["big_idea"]),
        "explanation": markdown.render(card["explanation_md"]),
        "practice": markdown.render(card["practice_md"]) if card["practice_md"] else "",
        "math": markdown.render(card["math_md"]) if card["math_md"] else "",
        "check_question": markdown.renderInline(card["check_question"]),
        "check_answer": markdown.renderInline(card["check_answer"]),
        "widget_name": markdown.renderInline(card["widget_name"] or ""),
        "widget_brief": markdown.renderInline(card["widget_brief"] or ""),
    }
    views = {part: link_card_references(html, known_card_ids) for part, html in views.items()}
    views["deep"] = build_deep_views(card, markdown, known_card_ids)
    return views


def build_deep_views(card, markdown, known_card_ids):
    def inline_with_card_links(text):
        return link_card_references(markdown.renderInline(text), known_card_ids)

    sections = []
    for title, text in card["deep_sections"]:
        section = {"title": title, "slug": "deep-" + slugify(title)}
        if title == CHECK_YOURSELF:
            section["quiz"] = [
                {
                    "question": inline_with_card_links(question),
                    "answer": inline_with_card_links(answer),
                }
                for question, answer in card["deep_quiz"]
            ]
        else:
            env = {"external_links": title == READ_FOR_THIS_CARD}
            section["html"] = link_card_references(markdown.render(text, env), known_card_ids)
        sections.append(section)
    return {"minutes": card["deep_minutes"], "sections": sections}


# The parts of the short version in the order the page shows them. A term is underlined
# only where it first appears in this order, and again once in the deep dive.
PARTS_IN_PAGE_ORDER = [
    "big_idea",
    "explanation",
    "practice",
    "math",
    "widget_name",
    "widget_brief",
    "check_question",
    "check_answer",
]


def annotate_deep_views(card_id, deep, matcher, seen_term_ids):
    """Wrap glossary terms in the deep dive, in page order. Code and links are skipped."""
    sections = []
    for section in deep["sections"]:
        annotated = dict(section)
        if "html" in section:
            annotated["html"] = annotate_html(section["html"], card_id, matcher, seen_term_ids)
        else:
            annotated["quiz"] = [
                {
                    "question": annotate_html(item["question"], card_id, matcher, seen_term_ids),
                    "answer": annotate_html(item["answer"], card_id, matcher, seen_term_ids),
                }
                for item in section["quiz"]
            ]
        sections.append(annotated)
    return {**deep, "sections": sections}


def annotate_card_views(card_id, views, matcher, terms_by_id, hidden_term_ids=()):
    """Wrap glossary terms in every part of one card.

    The short version and the deep dive are two layers: each term is underlined at its
    first use in each. Returns (annotated views, the terms that were wrapped).
    Terms in hidden_term_ids are never wrapped.
    """
    hidden = set(hidden_term_ids)
    seen_in_short_version, seen_in_deep_dive = set(hidden), set(hidden)
    annotated = {}
    for part in PARTS_IN_PAGE_ORDER:
        annotated[part] = annotate_html(views[part], card_id, matcher, seen_in_short_version)
    annotated["deep"] = annotate_deep_views(card_id, views["deep"], matcher, seen_in_deep_dive)
    wrapped_ids = (seen_in_short_version | seen_in_deep_dive) - hidden
    return annotated, [terms_by_id[term_id] for term_id in sorted(wrapped_ids)]
