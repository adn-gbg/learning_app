"""Wrap glossary terms in rendered card HTML.

Only text nodes are touched. The HTML is read with html.parser and written back
tag by tag, so markup is never searched with a regular expression.
"""

import re
from html import escape
from html.parser import HTMLParser

from app.content import CARD_ID, term_applies_to_card

# Text inside these is never annotated: code, links, headings and existing terms.
SKIPPED_TAGS = {"code", "pre", "a", "button", "h1", "h2", "h3", "h4", "h5", "h6"}


def term_button(term, matched_text):
    return (
        f'<button type="button" class="term term-{term["type"]}" data-term="{term["id"]}" '
        f'aria-describedby="popover">{escape(matched_text, quote=False)}</button>'
    )


def render_tag(tag, attributes, closing=">"):
    parts = [tag]
    for name, value in attributes:
        parts.append(name if value is None else f'{name}="{escape(value, quote=True)}"')
    return "<" + " ".join(parts) + closing


class TermWrapper(HTMLParser):
    def __init__(self, card_id, matcher, seen_term_ids):
        super().__init__(convert_charrefs=True)
        self.card_id = card_id
        self.matcher = matcher
        self.seen_term_ids = seen_term_ids
        self.output = []
        self.skipped_depth = 0

    def handle_starttag(self, tag, attrs):
        self.output.append(render_tag(tag, attrs))
        if tag in SKIPPED_TAGS:
            self.skipped_depth += 1

    def handle_startendtag(self, tag, attrs):
        self.output.append(render_tag(tag, attrs, closing=" />"))

    def handle_endtag(self, tag):
        self.output.append(f"</{tag}>")
        if tag in SKIPPED_TAGS:
            self.skipped_depth -= 1

    def handle_data(self, text):
        if self.skipped_depth:
            self.output.append(escape(text, quote=False))
            return
        position = 0
        for start, end, term in self.matcher.matches(text):
            if term["id"] in self.seen_term_ids or not term_applies_to_card(term, self.card_id):
                continue
            self.seen_term_ids.add(term["id"])
            self.output.append(escape(text[position:start], quote=False))
            self.output.append(term_button(term, text[start:end]))
            position = end
        self.output.append(escape(text[position:], quote=False))


def annotate_html(html, card_id, matcher, seen_term_ids):
    """Return html with the first use of each glossary term wrapped in a button.

    seen_term_ids is shared by all parts of one card, in page order, so a term is
    only wrapped once per card. Ids of newly wrapped terms are added to it.
    """
    wrapper = TermWrapper(card_id, matcher, seen_term_ids)
    wrapper.feed(html)
    wrapper.close()
    return "".join(wrapper.output)


# ---------------------------------------------------------------- links to other cards

CARD_REFERENCE = re.compile(rf"(?<![\w-])({CARD_ID})(?![\w-])")
CARD_URL_PREFIX = "/card/"


class CardLinker(TermWrapper):
    """Turns a mention such as F-10 or E-08 into a link, in text nodes only."""

    def __init__(self, known_card_ids):
        super().__init__(card_id=None, matcher=None, seen_term_ids=set())
        self.known_card_ids = known_card_ids

    def handle_data(self, text):
        if self.skipped_depth:
            self.output.append(escape(text, quote=False))
            return
        position = 0
        for match in CARD_REFERENCE.finditer(text):
            if match[1] not in self.known_card_ids:
                continue
            self.output.append(escape(text[position : match.start()], quote=False))
            self.output.append(f'<a href="{CARD_URL_PREFIX}{match[1]}">{match[1]}</a>')
            position = match.end()
        self.output.append(escape(text[position:], quote=False))


def link_card_references(html, known_card_ids):
    linker = CardLinker(known_card_ids)
    linker.feed(html)
    linker.close()
    return "".join(linker.output)
