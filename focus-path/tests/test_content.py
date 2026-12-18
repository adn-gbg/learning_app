import pytest

from app.content import (
    Content,
    ContentError,
    GlossaryMatcher,
    find_alias_collisions,
    parse_cards,
    parse_glossary,
)


def test_counts_match_the_shipped_file(content):
    assert len(content.cards) == 113
    assert content.lesson_count == 453
    assert len(content.terms) == 234


def test_every_course_has_its_cards(content):
    counts = {letter: len(content.cards_of_course(letter)) for letter in "MERIS"}
    assert counts == {"M": 15, "E": 19, "R": 28, "I": 22, "S": 29}


def test_core_path_has_eight_weeks_of_known_cards(content):
    assert [week["week"] for week in content.core_path] == list(range(1, 9))
    first_week = content.core_path[0]
    assert first_week["card_ids"] == ["M-04", "M-06", "M-09", "R-02", "R-05"]
    assert first_week["build"].startswith("Tensors in PyTorch")


def test_card_fields_are_filled(content):
    card = content.cards_by_id["E-09"]
    assert card["title"] == "Attention: each token looks around"
    assert card["core"] is True
    assert card["big_idea"].startswith("Attention lets each token")
    assert card["widget_name"] == "Who looks at whom"
    assert card["check_answer"] == "About 4×."
    assert len(card["sources"]) == 3
    assert [lesson["code"] for lesson in card["covers"]] == ["04.02", "04.05", "05.01", "05.02"]


def test_cards_have_every_required_field(content):
    for card in content.cards:
        assert card["big_idea"], card["id"]
        assert card["check_question"] and card["check_answer"], card["id"]
        assert card["covers"], card["id"]
        assert card["explanation_md"], card["id"]


def test_practice_and_math_are_split_out_of_the_explanation(content):
    card = content.cards_by_id["M-04"]
    assert card["practice_md"].startswith("Your customer table is already a matrix")
    assert card["math_md"].startswith("A matrix of shape (3, 2)")
    assert "In practice" not in card["explanation_md"]
    assert "Math in plain words" not in card["explanation_md"]


def test_a_paragraph_after_the_math_line_stays_in_the_explanation(content):
    card = content.cards_by_id["E-12"]
    assert card["math_md"].startswith("bytes = 2")
    assert "**GQA**" in card["explanation_md"]
    assert "GQA" not in card["math_md"]


def test_code_fence_survives_in_the_explanation(content):
    explanation = content.cards_by_id["I-07"]["explanation_md"]
    assert "```python" in explanation and "logits = model(ids)" in explanation


def test_scoped_terms_are_parsed(content):
    span = content.terms_by_id["ai:span"]
    assert span["scope"] == "M" and span["aliases"] == []
    trace = content.terms_by_id["ai:trace"]
    assert trace["scope"] == "SRI"


def test_symbol_terms_get_stable_ids(content):
    assert content.terms_by_id["ai:kl-divergence"]["aliases"] == ["KL"]
    assert content.terms_by_id["ai:sym-3a3"]["term"] == "Σ"


def test_own_term_name_beats_another_terms_alias(content):
    # "standard deviation" is an alias of σ and also a term of its own
    hits = list(content.matcher.matches("the standard deviation of x"))
    assert [term["term"] for _, _, term in hits] == ["standard deviation"]


def test_alias_collisions_are_reported():
    terms = [
        {"term": "a", "aliases": ["shared"]},
        {"term": "b", "aliases": ["Shared"]},
    ]
    assert find_alias_collisions(terms) == {"shared": ["a", "b"]}


# ---- malformed input gives a message that names the card and the field

GOOD_CARD = """### M-01 Sets
**Covers:** ml-math 01.01 Sets

**Big idea:** A set is a collection.

Body text.

**Check:** Q? → *A.*

> **Build this:** "Thing". Does a thing.

**Free sources:** [Book](https://example.com/book)

#### Deep dive

##### How it works
A set holds things.

##### Check yourself
1. Is {1} a set? → *Yes.*
2. Is a bag a set? → *Not quite.*

##### Read for this card
Written from general knowledge.
"""


def make_text(card_text, core_path="| 1 | M-01 | Build |"):
    return (
        "| Week | Read these cards | Build |\n|---|---|---|\n"
        + core_path
        + "\n\n# Part 1: ML Math\n\nIntro.\n\n"
        + card_text
        + "\n# Part 6: Your project ladder\n\nIntro.\n\n# Part 7: Glossary\n\n# Appendix A\n"
    )


def test_a_good_minimal_file_loads():
    content = Content(make_text(GOOD_CARD))
    assert [card["id"] for card in content.cards] == ["M-01"]


@pytest.mark.parametrize(
    ("line_to_remove", "field_name"),
    [
        ("**Big idea:** A set is a collection.\n", "Big idea"),
        ("**Check:** Q? → *A.*\n", "Check"),
        ("**Covers:** ml-math 01.01 Sets\n", "Covers"),
    ],
)
def test_missing_field_names_card_and_field(line_to_remove, field_name):
    broken = GOOD_CARD.replace(line_to_remove, "")
    with pytest.raises(ContentError) as error:
        Content(make_text(broken))
    assert "M-01" in str(error.value) and field_name in str(error.value)


def test_a_card_without_a_deep_dive_is_rejected():
    without_deep_dive = GOOD_CARD.split("#### Deep dive")[0]
    with pytest.raises(ContentError, match="M-01.*Deep dive"):
        Content(make_text(without_deep_dive))


def test_a_deep_dive_question_that_is_not_in_the_expected_shape_is_rejected():
    broken = GOOD_CARD.replace("1. Is {1} a set? → *Yes.*", "1. Is {1} a set? Yes.")
    with pytest.raises(ContentError, match="M-01.*Check yourself"):
        Content(make_text(broken))


def test_a_small_deep_dive_is_split_into_sections_and_questions():
    card = Content(make_text(GOOD_CARD)).cards[0]
    assert [title for title, _ in card["deep_sections"]] == [
        "How it works",
        "Check yourself",
        "Read for this card",
    ]
    assert card["deep_quiz"] == [("Is {1} a set?", "Yes."), ("Is a bag a set?", "Not quite.")]
    assert "A set holds things." not in card["explanation_md"]
    assert card["explanation_md"] == "Body text."


def test_repeated_card_id_is_rejected():
    with pytest.raises(ContentError, match="M-01.*more than once"):
        Content(make_text(GOOD_CARD + "\n" + GOOD_CARD))


def test_core_path_with_unknown_card_is_rejected():
    with pytest.raises(ContentError, match="M-99"):
        Content(make_text(GOOD_CARD, core_path="| 1 | M-01, M-99 | Build |"))


def test_matcher_and_parsers_work_on_the_shipped_text(content_text):
    cards, terms = parse_cards(content_text), parse_glossary(content_text)
    matcher = GlossaryMatcher(terms)
    used = {
        term["term"]
        for card in cards
        for _, _, term in matcher.matches(card["big_idea"] + "\n" + card["explanation_md"])
    }
    assert len(used) > 200


# ---- the deep dive (version 3)

DEEP_SECTION_ORDER = [
    "How it works",
    "Worked example",
    "In code",
    "When to use it",
    "Common mistakes",
    "Check yourself",
    "Read for this card",
]


def test_every_card_has_a_deep_dive_with_the_counts_from_the_spec(content, fraud_content):
    for track_content, cards, questions, with_code, with_links in [
        (content, 113, 339, 113, 66),
        (fraud_content, 52, 156, 52, 25),
    ]:
        deep_cards = [card for card in track_content.cards if card["deep_md"]]
        assert len(deep_cards) == cards
        assert sum(len(card["deep_quiz"]) for card in track_content.cards) == questions
        assert sum("In code" in dict(card["deep_sections"]) for card in deep_cards) == with_code
        assert (
            sum(
                "](http" in dict(card["deep_sections"]).get("Read for this card", "")
                for card in deep_cards
            )
            == with_links
        )


def test_deep_dive_sections_come_in_the_order_of_the_spec(content, fraud_content):
    for card in [*content.cards, *fraud_content.cards]:
        titles = [title for title, _ in card["deep_sections"]]
        assert titles == DEEP_SECTION_ORDER, card["id"]


def test_deep_dive_text_does_not_leak_into_the_short_version(content, fraud_content):
    for card in [*content.cards, *fraud_content.cards]:
        short_version = " ".join(
            [
                card["big_idea"],
                card["explanation_md"],
                card["practice_md"],
                card["math_md"],
                card["check_question"],
                card["check_answer"],
            ]
        )
        assert "Deep dive" not in short_version, card["id"]
        assert "#####" not in short_version, card["id"]
        # a worked example may repeat a sentence of the short version, but the reading list
        # and the quiz answers belong to the deep dive only
        sections = dict(card["deep_sections"])
        assert sections["Read for this card"] not in short_version, card["id"]
        for _, answer in card["deep_quiz"]:
            assert f"→ *{answer}*" not in short_version, card["id"]


def test_a_deep_dive_section_is_not_mistaken_for_a_short_version_field(content):
    """The deep dive has its own 'Check yourself' list; the card's single Check stays separate."""
    card = content.cards_by_id["E-09"]
    assert card["check_question"].startswith("Prompt length doubles")
    assert [question for question, _ in card["deep_quiz"]][0].startswith("Why the mask")
    assert card["deep_quiz"][1][1] == "About four times for the score matrix."


def test_the_in_code_section_keeps_the_exact_python_block(content):
    code_section = dict(content.cards_by_id["E-09"]["deep_sections"])["In code"]
    assert code_section.startswith("```python\nimport torch, torch.nn.functional as F")
    assert "F.scaled_dot_product_attention(q, k, v, is_causal=True)" in code_section


def test_every_deep_dive_has_a_reading_time_of_at_least_one_minute(content, fraud_content):
    for card in [*content.cards, *fraud_content.cards]:
        assert card["deep_minutes"] >= 1


def test_the_reference_parser_in_the_spec_agrees_with_ours(content_text, content):
    """Run the spec's own parser (section 3.3) over the same text and compare."""
    import re
    from pathlib import Path

    spec_text = (Path(__file__).resolve().parent.parent.parent / "webapp_build_spec.md").read_text(
        encoding="utf-8"
    )
    spec_code = re.search(r"```python\n(\"\"\"Reference parser.*?)```", spec_text, re.S)
    if spec_code is None:
        pytest.skip("the spec file is not next to the app folder")
    namespace = {"__name__": "reference"}
    exec(compile(spec_code[1], "reference_parser", "exec"), namespace)  # noqa: S102
    reference_cards = namespace["parse_cards"](content_text)
    assert [card["id"] for card in reference_cards] == [card["id"] for card in content.cards]
    for reference, ours in zip(reference_cards, content.cards, strict=True):
        assert reference["deep_sections"] == ours["deep_sections"], ours["id"]
        assert reference["deep_quiz"] == ours["deep_quiz"], ours["id"]
