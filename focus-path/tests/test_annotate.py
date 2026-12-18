"""Section 4 of the spec: where glossary terms are and are not wrapped."""

from html.parser import HTMLParser

import pytest
from card_html import html_pieces, joined_html

from app.annotate import annotate_html
from app.content import GlossaryMatcher

VOID_TAGS = {"br", "hr", "img", "input"}


def make_term(name, kind="tech", aliases=(), scope=""):
    return {
        "id": name.lower().replace(" ", "-"),
        "term": name,
        "type": kind,
        "aliases": list(aliases),
        "scope": scope,
        "definition": "d",
        "example": "e",
    }


TERMS = [
    make_term("rank", "math"),
    make_term("re-rank", aliases=[]),
    make_term("CAP"),
    make_term("KV cache"),
    make_term("cache"),
    make_term("span", "math", scope="M"),
    make_term("Σ", "math", aliases=["sigma"]),
    make_term("softmax", "math"),
]
MATCHER = GlossaryMatcher(TERMS)


def annotate(html, card_id="E-01"):
    return annotate_html(html, card_id, MATCHER, set())


def wrapped_terms(html):
    """The data-term ids of every wrapped term, in order."""
    found = []

    class Finder(HTMLParser):
        def handle_starttag(self, tag, attrs):
            attributes = dict(attrs)
            if tag == "button" and "data-term" in attributes:
                found.append(attributes["data-term"])

    Finder().feed(html)
    return found


def test_rank_is_not_matched_inside_re_rank():
    assert wrapped_terms(annotate("<p>We re-rank the results.</p>")) == ["re-rank"]
    assert wrapped_terms(annotate("<p>A re-ranked list.</p>")) == []


def test_ordinary_word_is_wrapped_ignoring_case():
    assert wrapped_terms(annotate("<p>Rank matters.</p>")) == ["rank"]


def test_cap_acronym_keeps_its_case():
    assert wrapped_terms(annotate("<p>Please cap requests per user.</p>")) == []
    assert wrapped_terms(annotate("<p>The CAP theorem.</p>")) == ["cap"]


def test_longest_form_wins():
    assert wrapped_terms(annotate("<p>The KV cache grows.</p>")) == ["kv-cache"]


def test_only_the_first_occurrence_is_wrapped():
    html = annotate("<p>A cache here.</p><p>Another cache there, and cache again.</p>")
    assert wrapped_terms(html) == ["cache"]
    assert html.count(">cache</button>") == 1
    assert html.count("cache") == 4  # three words, plus the data-term attribute


def test_first_occurrence_is_counted_across_all_parts_of_a_card():
    seen = set()
    first = annotate_html("<p>cache</p>", "E-01", MATCHER, seen)
    second = annotate_html("<p>cache again</p>", "E-01", MATCHER, seen)
    assert wrapped_terms(first) == ["cache"]
    assert wrapped_terms(second) == []


@pytest.mark.parametrize(
    "html",
    [
        "<p>Use <code>cache</code> here.</p>",
        "<pre><code>cache = {}</code></pre>",
        '<p>See <a href="https://example.com">the cache docs</a>.</p>',
        "<h2>The cache</h2>",
    ],
)
def test_nothing_is_wrapped_inside_code_links_headings_or_existing_terms(html):
    assert wrapped_terms(annotate(html)) == []


def test_an_existing_term_button_is_left_alone():
    html = annotate('<p><button class="term" data-term="x">cache</button></p>')
    assert wrapped_terms(html) == ["x"]


def test_text_after_a_skipped_element_is_still_wrapped():
    html = annotate("<p><code>cache</code> and the cache</p>")
    assert wrapped_terms(html) == ["cache"]


def test_term_outside_its_scope_is_not_wrapped():
    assert wrapped_terms(annotate("<p>The span of two vectors.</p>", "E-09")) == []
    assert wrapped_terms(annotate("<p>The span of two vectors.</p>", "M-04")) == ["span"]


def test_out_of_scope_hit_does_not_use_up_the_first_occurrence():
    seen = set()
    annotate_html("<p>span</p>", "E-01", MATCHER, seen)
    assert wrapped_terms(annotate_html("<p>span</p>", "M-01", MATCHER, seen)) == ["span"]


def test_symbols_and_aliases_are_matched():
    assert wrapped_terms(annotate("<p>Add them up with Σ.</p>")) == ["σ"]
    assert wrapped_terms(annotate("<p>The sigma sign.</p>")) == ["σ"]


def test_wrapper_markup_has_the_documented_shape():
    html = annotate("<p>Take the softmax now.</p>")
    assert (
        '<button type="button" class="term term-math" data-term="softmax" '
        'aria-describedby="popover">softmax</button>'
    ) in html


def test_tech_and_math_terms_get_different_classes():
    html = annotate("<p>rank and CAP</p>")
    assert "term term-math" in html and "term term-tech" in html


def test_markup_and_escaping_are_preserved():
    html = annotate('<p>a &lt; b &amp; <strong class="x">rank</strong> "q"</p>')
    assert "a &lt; b &amp; " in html
    assert '<strong class="x"><button' in html


def test_void_tags_survive():
    html = annotate("<p>one<br />two rank</p><hr />")
    assert "<br />" in html and "<hr />" in html


def test_output_is_well_formed_html():
    source = (
        "<p>The KV cache and <em>rank</em> of a <a href='#'>matrix</a></p>"
        "<ul><li>cache</li><li><code>x</code> softmax</li></ul>"
        "<table><tr><td>Σ</td></tr></table>"
    )
    assert_balanced(annotate(source))


def assert_balanced(html):
    stack = []

    class Checker(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if tag not in VOID_TAGS:
                stack.append(tag)

        def handle_endtag(self, tag):
            assert stack and stack[-1] == tag, f"unbalanced </{tag}>"
            stack.pop()

    Checker().feed(html)
    assert stack == []


# ---- against the real glossary and cards ----


def test_every_card_page_part_stays_well_formed(client_with_views):
    for views in client_with_views.card_views.values():
        for html in html_pieces(views):
            assert_balanced(html)


def test_real_cards_never_wrap_inside_code(client_with_views):
    views = client_with_views.card_views["I-07"]
    assert '<code class="language-python">' in views["explanation"]
    for part in html_pieces(views):
        assert "<code><button" not in part and "<pre><code><button" not in part


def test_rank_is_not_wrapped_inside_re_rank_in_real_text(client_with_views):
    # E-05 says "re-rank" (a form of reranker) and also uses the plain word "rank"
    explanation = client_with_views.card_views["E-05"]["explanation"]
    assert "re-rank" in explanation
    assert "re-<button" not in explanation


def test_standard_deviation_and_expected_value_have_their_own_terms(client_with_views):
    m13 = joined_html(client_with_views.card_views["M-13"])
    assert 'data-term="ai:standard-deviation"' in m13
    m11 = joined_html(client_with_views.card_views["M-11"])
    assert 'data-term="ai:expected-value"' in m11


def test_each_glossary_entry_is_short_enough_for_a_popover(content):
    for term in content.terms:
        words = " ".join([term["term"], term["definition"], term["example"]]).split()
        assert len(words) < 60, term["term"]


def test_each_fraud_glossary_entry_is_short_enough_for_a_popover(fraud_content):
    for term in fraud_content.terms:
        words = " ".join([term["term"], term["definition"], term["example"]]).split()
        assert len(words) < 60, term["term"]
