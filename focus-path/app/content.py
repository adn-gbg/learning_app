"""Read the content files (one per track): cards, glossary terms, core path, projects.

The content files are the single source of truth. Nothing in this module hard-codes
card text; it only knows the shapes described in the build spec, section 3.
"""

import hashlib
import re
from collections import Counter
from pathlib import Path

# One content file per track. The AI track has five courses, the fraud track has one.
TRACKS = {
    "ai": {
        "key": "ai",
        "name": "AI",
        "title": "AI Engineering, Research and Ops",
        "file": "learning_content.md",
        "letters": "MERIS",
    },
    "fraud": {
        "key": "fraud",
        "name": "Fraud",
        "title": "Fraud Management and Detection",
        "file": "fraud_content.md",
        "letters": "F",
    },
}
DEFAULT_TRACK = "ai"

COURSES = {
    "M": {"key": "math", "name": "ML Math"},
    "E": {"key": "engineering", "name": "AI Engineering"},
    "R": {"key": "research", "name": "AI Research"},
    "I": {"key": "inference", "name": "Inference Engineering"},
    "S": {"key": "systems", "name": "System Design"},
    "F": {"key": "fraud", "name": "Fraud Management"},
}
COURSE_LETTER_BY_KEY = {course["key"]: letter for letter, course in COURSES.items()}
TRACK_KEY_BY_LETTER = {
    letter: track["key"] for track in TRACKS.values() for letter in track["letters"]
}

CARD_LETTERS = "MERISF"
CARD_ID = rf"[{CARD_LETTERS}]-\d\d"
CARD_HEADING = re.compile(rf"^### ({CARD_ID}) (⭐ )?(.+)$")
GLOSSARY_LINE = re.compile(r"^- \*\*(.+?)\*\* \{(.*?)\} — (.+?) e\.g\. (.+)$")
PART_HEADING = re.compile(r"^# Part (\d+): (.+)$", re.M)

# Lines that become card fields and are removed from the free-text body.
FIELD_LINE_STARTS = r"(\*\*Covers:|\*\*Big idea:|\*\*Check:|> \*\*Build this:|\*\*Free sources:)"
PRACTICE_MARKER = "**In practice:** "
MATH_MARKER = "**Math in plain words:** "

# The deep dive follows the short version, under this heading, in sections of '##### Title'.
DEEP_DIVE_HEADING = "\n#### Deep dive\n"
DEEP_SECTION_HEADING = re.compile(r"^##### (.+)$", re.M)
DEEP_QUIZ_LINE = re.compile(r"^\d+\. (.+?) → \*(.+)\*$", re.M)
NUMBERED_LINE = re.compile(r"^\d+\. ", re.M)
CHECK_YOURSELF = "Check yourself"
DEEP_WORDS_PER_MINUTE = 120  # slow on purpose: this is study reading, not skimming


class ContentError(Exception):
    """The content file does not follow the shape the app expects."""


# ---------------------------------------------------------------- cards


def parse_cards(text):
    cards = []
    card_blocks = re.split(rf"(?=^### {CARD_ID} )", text, flags=re.M)[1:]
    for block in card_blocks:
        block = block.split("\n---\n")[0].strip()
        heading, body = block.split("\n", 1)
        heading_match = CARD_HEADING.match(heading)
        if not heading_match:
            raise ContentError(f"Card heading not understood: {heading!r}")
        card_id = heading_match[1]
        body, deep_heading, deep_md = body.partition(DEEP_DIVE_HEADING)
        if not deep_heading:
            raise ContentError(f"{card_id}: missing field 'Deep dive'")
        body = body.strip()

        covers_text = required_line(body, card_id, r"^\*\*Covers:\*\* (.+)$", "Covers")[1]
        big_idea = required_line(body, card_id, r"^\*\*Big idea:\*\* (.+)$", "Big idea")[1]
        check = required_line(body, card_id, r"^\*\*Check:\*\* (.+?) → \*(.+)\*$", "Check")
        build = re.search(r'^> \*\*Build this:\*\* "(.+?)"\.? (.+)$', body, re.M)
        sources_line = re.search(r"^\*\*Free sources:\*\* (.+)$", body, re.M)

        explanation_md, practice_md, math_md = split_body_sections(body)
        deep_sections, deep_quiz = parse_deep(card_id, deep_md)
        cards.append(
            {
                "id": card_id,
                "course_letter": card_id[0],
                "course": COURSES[card_id[0]]["name"],
                "core": bool(heading_match[2]),
                "title": heading_match[3],
                "covers": [parse_covered_lesson(item) for item in covers_text.split("; ")],
                "big_idea": big_idea,
                "explanation_md": explanation_md,
                "practice_md": practice_md,
                "math_md": math_md,
                "check_question": check[1],
                "check_answer": check[2],
                "widget_name": build[1] if build else None,
                "widget_brief": build[2] if build else None,
                "sources": parse_sources(sources_line[1]) if sources_line else [],
                "deep_md": deep_md.strip(),
                "deep_sections": deep_sections,
                "deep_quiz": deep_quiz,
                "deep_minutes": max(1, round(len(deep_md.split()) / DEEP_WORDS_PER_MINUTE)),
            }
        )
    return cards


def parse_deep(card_id, deep_md):
    """Split a deep dive into (title, markdown) sections and pull out its quiz questions.

    The quiz comes from the 'Check yourself' section as (question, answer) pairs, so the
    page can keep the answers hidden.
    """
    pieces = DEEP_SECTION_HEADING.split(deep_md)[1:]  # title, body, title, body, ...
    sections = [
        (title.strip(), text.strip()) for title, text in zip(pieces[::2], pieces[1::2], strict=True)
    ]
    if not sections:
        raise ContentError(f"{card_id}: the deep dive has no '##### ' sections")
    check_text = dict(sections).get(CHECK_YOURSELF, "")
    quiz = DEEP_QUIZ_LINE.findall(check_text)
    if len(quiz) != len(NUMBERED_LINE.findall(check_text)):
        raise ContentError(
            f"{card_id}: a '{CHECK_YOURSELF}' line in the deep dive is not 'question → *answer*'"
        )
    return sections, quiz


def required_line(body, card_id, pattern, field_name):
    match = re.search(pattern, body, re.M)
    if not match:
        raise ContentError(f"{card_id}: missing field '{field_name}'")
    return match


def parse_covered_lesson(item):
    course, code, title = item.split(" ", 2)
    return {"course": course, "code": code, "title": title}


def parse_sources(sources_text):
    return re.findall(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", sources_text)


def split_body_sections(body):
    """Return (explanation, in practice, math in plain words) as markdown strings.

    Each marker paragraph is taken out on its own, so a paragraph that follows it
    (for example the GQA note in E-12) stays in the explanation.
    """
    without_field_lines = re.sub(rf"^{FIELD_LINE_STARTS}.*$", "", body, flags=re.M)
    explanation, practice, math = [], [], []
    for paragraph in split_paragraphs(without_field_lines):
        if paragraph.startswith(PRACTICE_MARKER):
            practice.append(paragraph.removeprefix(PRACTICE_MARKER))
        elif paragraph.startswith(MATH_MARKER):
            math.append(paragraph.removeprefix(MATH_MARKER))
        else:
            explanation.append(paragraph)
    return "\n\n".join(explanation), "\n\n".join(practice), "\n\n".join(math)


def split_paragraphs(markdown_text):
    """Split on blank lines, but never inside a code fence."""
    paragraphs, current, inside_fence = [], [], False
    for line in markdown_text.splitlines():
        if line.startswith("```"):
            inside_fence = not inside_fence
        if line.strip() == "" and not inside_fence:
            if current:
                paragraphs.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        paragraphs.append("\n".join(current))
    return paragraphs


# ---------------------------------------------------------------- parts, core path


def split_parts(text):
    """Each '# Part N: Name' as {number, name, body}. The appendices are left out."""
    main_text = text.split("\n# Appendix A")[0]
    headings = list(PART_HEADING.finditer(main_text))
    parts = []
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(main_text)
        parts.append(
            {
                "number": int(heading[1]),
                "name": heading[2].strip(),
                "body": main_text[heading.end() : end].strip(),
            }
        )
    return parts


def find_part(parts, words_in_heading):
    """The part whose heading contains these words (the number differs between files)."""
    for part in parts:
        if words_in_heading in part["name"].lower():
            return part
    return None


def part_intro(part_body):
    """The text between a part heading and its first card, without the trailing rule."""
    intro = re.split(r"^### ", part_body, maxsplit=1, flags=re.M)[0].strip()
    return intro.removesuffix("---").strip()


def parse_core_path(text):
    """The table whose header starts with 'Week', plus its heading note and the line after it."""
    first_part = PART_HEADING.search(text)
    intro = text[: first_part.start()] if first_part else text
    lines = intro.splitlines()
    header_index = next((i for i, line in enumerate(lines) if re.match(r"^\| Week \|", line)), None)
    if header_index is None:
        return [], "", ""
    weeks, row_index = [], header_index + 2  # skip the header and the |---| line
    while row_index < len(lines) and lines[row_index].startswith("|"):
        cells = [cell.strip() for cell in lines[row_index].strip().strip("|").split("|")]
        card_ids = [card_id.strip() for card_id in cells[1].split(",")]
        weeks.append({"week": int(cells[0]), "card_ids": card_ids, "build": cells[2]})
        row_index += 1
    heading = re.search(r"^## Core path \((.+)\)$", intro, re.M)
    after_table = next((line for line in lines[row_index:] if line.strip()), "")
    if after_table.startswith("#"):
        after_table = ""
    return weeks, (heading[1] if heading else ""), after_table


# ---------------------------------------------------------------- projects (project ladder part)

# How the "Covers:" lines name the five courses.
LESSON_COURSE_NAMES = {
    "ml-math": "ML Math",
    "ai-eng": "AI Engineering",
    "ai-research": "AI Research",
    "inference": "Inference Engineering",
    "system": "System Design",
    "fraud": "Fraud Management",
}

CHECKLIST_ITEM = re.compile(r"^- \[ \] (.+)$", re.M)


def task_id(project_title, task_text):
    """Stable id from the words, so reordering the file does not lose ticks."""
    return hashlib.sha1(f"{project_title}\n{task_text}".encode()).hexdigest()[:16]


def parse_project_part(part_body):
    """Return (intro, projects, other sections) from the project ladder part.

    A project is a '## ' section with '- [ ]' items. The other sections (starting kit,
    datasets table, research mini-project, attention tips) are kept as markdown to show
    as they are.
    """
    intro_and_sections = re.split(r"^## ", part_body, flags=re.M)
    intro = intro_and_sections[0].strip()
    projects, other_sections = [], []
    for section in intro_and_sections[1:]:
        title, body = section.split("\n", 1)
        body = body.strip().removesuffix("---").strip()
        task_texts = CHECKLIST_ITEM.findall(body)
        if not task_texts:
            other_sections.append({"title": title, "body_md": body})
            continue

        def line_after(label, body=body):
            match = re.search(rf"^\*\*{re.escape(label)}\*\* (.+)$", body, re.M)
            return match[1] if match else None

        cards_line = line_after("Cards:") or ""
        projects.append(
            {
                "title": title,
                "goal": line_after("Goal:"),
                "card_ids": re.findall(CARD_ID, cards_line),
                "tasks": [
                    {"id": task_id(title, task_text), "text": task_text} for task_text in task_texts
                ],
                "done_when": line_after("Done when:"),
                "if_stuck": line_after("If stuck for 30 minutes:"),
            }
        )
    return intro, projects, other_sections


# ---------------------------------------------------------------- glossary


def parse_glossary(glossary_text, track_key=DEFAULT_TRACK):
    terms = []
    for line in glossary_text.splitlines():
        match = GLOSSARY_LINE.match(line)
        if not match:
            continue
        fields = [field.strip() for field in match[2].split(";")]
        aliases = [a.strip() for a in fields[1].split(",") if a.strip()] if len(fields) > 1 else []
        scope = fields[2].removeprefix("scope=") if len(fields) > 2 else ""
        terms.append(
            {
                "id": term_id(match[1], track_key),
                "track": track_key,
                "term": match[1],
                "type": fields[0],
                "aliases": aliases,
                "scope": scope,
                "definition": match[3],
                "example": match[4],
            }
        )
    return terms


def term_id(term, track_key=DEFAULT_TRACK):
    """A stable id such as 'fraud:precision'. Pure symbols such as Σ use their code points."""
    slug = re.sub(r"[^a-z0-9]+", "-", term.lower()).strip("-")
    if not slug:
        slug = "sym-" + "-".join(f"{ord(character):x}" for character in term)
    return f"{track_key}:{slug}"


def _pattern_for(form):
    pattern = re.escape(form)
    if form[0].isalnum():
        pattern = r"(?<![\w-])" + pattern
    if form[-1].isalnum():
        pattern += r"(?![\w-])"
    # acronyms and symbols keep their case; ordinary words ignore it
    keeps_case = form.isupper() or not any(c.isalpha() and c.isascii() for c in form)
    return pattern if keeps_case else f"(?i:{pattern})"


class GlossaryMatcher:
    """Finds glossary terms in plain text. Longest form wins at each position.

    Forms are looked up by their first letter, and forms that start with a letter
    or digit are only tried at the start of a word. This is much faster than one
    big alternation of every form, and gives the same matches.
    """

    def __init__(self, terms):
        term_by_form = {}
        for term in terms:  # a term's own name beats another term's alias
            term_by_form.setdefault(term["term"], term)
        for term in terms:
            for alias in term["aliases"]:
                term_by_form.setdefault(alias, term)

        self.word_forms = {}  # first letter -> [(pattern, term)], longest form first
        self.symbol_forms = {}
        for form in sorted(term_by_form, key=len, reverse=True):
            candidate = (re.compile(_pattern_for(form)), term_by_form[form])
            table = self.word_forms if form[0].isalnum() else self.symbol_forms
            table.setdefault(form[0].lower(), []).append(candidate)

    def matches(self, text):
        """Yield (start, end, term) for every hit, before scope and first-hit rules."""
        position = 0
        while position < len(text):
            first_letter = text[position].lower()
            candidates = list(self.symbol_forms.get(first_letter, ()))
            if not (position > 0 and is_word_character(text[position - 1])):
                candidates = self.word_forms.get(first_letter, []) + candidates
            for pattern, term in candidates:
                match = pattern.match(text, position)
                if match:
                    yield match.start(), match.end(), term
                    position = match.end()
                    break
            else:
                position += 1


def is_word_character(character):
    return character.isalnum() or character in "_-"


def term_applies_to_card(term, card_id):
    return not term["scope"] or card_id[0] in term["scope"]


def find_alias_collisions(terms):
    """Forms (case-folded) defined by more than one term, as {form: [term, ...]}."""
    owners = {}
    for term in terms:
        for form in [term["term"], *term["aliases"]]:
            owners.setdefault(form.casefold(), []).append(term["term"])
    return {form: names for form, names in owners.items() if len(set(names)) > 1}


# ---------------------------------------------------------------- the whole file


class Content:
    """One track's content file."""

    def __init__(self, text, track_key=DEFAULT_TRACK):
        self.track = TRACKS[track_key]
        self.cards = parse_cards(text)
        parts = split_parts(text)
        glossary_part = find_part(parts, "glossary")
        self.terms = parse_glossary(glossary_part["body"] if glossary_part else "", track_key)
        self.core_path, self.core_path_note, self.core_path_footnote = parse_core_path(text)
        project_part = find_part(parts, "project ladder")
        self.projects_intro, self.projects, self.project_sections = (
            parse_project_part(project_part["body"]) if project_part else ("", [], [])
        )
        self.task_ids = {task["id"] for project in self.projects for task in project["tasks"]}
        self.cards_by_id = {card["id"]: card for card in self.cards}
        self.terms_by_id = {term["id"]: term for term in self.terms}
        self.matcher = GlossaryMatcher(self.terms)
        self.lesson_count = sum(len(card["covers"]) for card in self.cards)
        self.parts = self.card_parts(parts)
        self.validate()

    def card_parts(self, parts):
        """The parts that hold cards, each with its intro line and its cards.

        short_name is what the sidebar and the bottom bar show: the course name when a
        course is one part (the AI track), else the part's own name (the fraud track).
        """
        result = []
        parts_with_cards = [
            (part, re.findall(rf"^### ({CARD_ID}) ", part["body"], re.M)) for part in parts
        ]
        parts_with_cards = [(part, card_ids) for part, card_ids in parts_with_cards if card_ids]
        parts_per_course = Counter(card_ids[0][0] for _, card_ids in parts_with_cards)
        for part, card_ids in parts_with_cards:
            letter = card_ids[0][0]
            short_name = COURSES[letter]["name"] if parts_per_course[letter] == 1 else part["name"]
            for card_id in card_ids:
                self.cards_by_id[card_id]["part"] = part["name"]
                self.cards_by_id[card_id]["part_number"] = part["number"]
            result.append(
                {
                    "number": part["number"],
                    "name": part["name"],
                    "short_name": short_name,
                    "intro": part_intro(part["body"]),
                    "course_letter": card_ids[0][0],
                    "cards": [self.cards_by_id[card_id] for card_id in card_ids],
                }
            )
        return result

    def validate(self):
        seen = set()
        for card in self.cards:
            if card["id"] in seen:
                raise ContentError(f"{card['id']}: card id appears more than once")
            seen.add(card["id"])
            if card["course_letter"] not in self.track["letters"]:
                letters = self.track["letters"]
                raise ContentError(
                    f"{card['id']}: a {self.track['key']} card must start with {letters}"
                )
        for week in self.core_path:
            for card_id in week["card_ids"]:
                if card_id not in self.cards_by_id:
                    raise ContentError(f"Core path week {week['week']}: unknown card {card_id}")
        term_ids = [term["id"] for term in self.terms]
        for term_identifier in set(term_ids):
            if term_ids.count(term_identifier) > 1:
                raise ContentError(f"Glossary: id '{term_identifier}' is used by two terms")

    def cards_of_course(self, course_letter):
        return [card for card in self.cards if card["course_letter"] == course_letter]

    def parts_of_course(self, course_letter):
        return [part for part in self.parts if part["course_letter"] == course_letter]

    def courses(self):
        """This track's courses in the order of its card letters."""
        return [
            {"letter": letter, "key": COURSES[letter]["key"], "name": COURSES[letter]["name"]}
            for letter in self.track["letters"]
        ]

    def part_of_card(self, card_id):
        for part in self.parts:
            if any(card["id"] == card_id for card in part["cards"]):
                return part
        return None

    def week_of_card(self, card_id):
        for week in self.core_path:
            if card_id in week["card_ids"]:
                return week
        return None


class AllContent:
    """Every track together. Card ids are unique across all of them."""

    def __init__(self, tracks):
        self.tracks = tracks
        self.cards_by_id = {}
        self.terms_by_id = {}
        self.task_ids = set()
        for content in tracks.values():
            for card_id in content.cards_by_id:
                if card_id in self.cards_by_id:
                    raise ContentError(f"{card_id}: card id is used in two content files")
                self.cards_by_id[card_id] = content.cards_by_id[card_id]
            self.terms_by_id.update(content.terms_by_id)
            self.task_ids |= content.task_ids
        self.check_project_cards()

    def check_project_cards(self):
        """A project may name cards of the other track (the fraud assistant uses E-08)."""
        for content in self.tracks.values():
            for project in content.projects:
                for card_id in project["card_ids"]:
                    if card_id not in self.cards_by_id:
                        raise ContentError(
                            f"{content.track['file']}: project '{project['title']}' "
                            f"names unknown card {card_id}"
                        )

    def track_of_card(self, card_id):
        return TRACK_KEY_BY_LETTER[card_id[0]]

    def content_of_card(self, card_id):
        return self.tracks[self.track_of_card(card_id)]


def load_content(content_dir):
    """Read every track's file from the content folder. Errors name the file."""
    tracks = {}
    for track_key, track in TRACKS.items():
        path = Path(content_dir) / track["file"]
        try:
            tracks[track_key] = Content(path.read_text(encoding="utf-8"), track_key)
        except ContentError as error:
            raise ContentError(f"{track['file']}: {error}") from error
    return AllContent(tracks)
