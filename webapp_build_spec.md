# Build Spec v3: "Focus Path", a local learning web app with two tracks (Python + Flask)

**Audience of this file:** a coding agent. Read all of it before writing code. Two companion files hold every word of course content. Build the app around them.

| Track key | Track name | Content file | Cards |
|---|---|---|---|
| `ai` | AI Engineering, Research and Ops | `learning_content.md` | M, E, R, I, S |
| `fraud` | Fraud Management and Detection | `fraud_content.md` | F |

### Already built from v1 or v2? Upgrade, do not rebuild
Keep the existing code, `progress.db` and all user data. Back up `progress.db` first.

**Version 3 changes (what is new)**
1. Both content files changed: every card now has a **Deep dive** after the short version (3.4). Replace the files in `content/`.
2. Replace the parser with the version in 3.3. It separates the short version from the deep dive.
3. New page layout: top bar, **left navigation sidebar**, wide reading column with larger text, bottom previous/next bar (1.8). This replaces the old narrow card.
4. Deep dive on the card page: closed by default, with section chips, hidden quiz answers and copyable code (1.9).
5. Glossary underlines and search now cover the deep dive too (4, 2.3). Rebuild the search table.
6. Extend the tests (section 8), then run all of them.

**Also needed if the app is still v1 (no fraud track):** add `content/fraud_content.md` and tracks (1.6 F16); find the project and glossary parts by heading text; load one glossary per track; add `track` to `state` and to the search table; add the six fraud widgets (5.4).

---

## 0. Instructions to the agent

1. Build in the milestone order of section 9. Each milestone must run and pass its tests before the next.
2. The two files in `content/` are the **single source of truth**. Never hard-code card text, glossary terms or source links in templates or JavaScript. Do not rewrite or "improve" the content.
3. No build step, no Node, no external CDN at runtime. Vendor any library into `app/static/vendor/` with its licence.
4. No accounts, no telemetry, no calls to paid APIs. The app runs offline on `127.0.0.1`.
5. This is an original product. Do not copy the name, logo, branding, colours, text, images or code of fanout.sh. The owner likes its **page structure** (sidebar, wide reading column, bottom bar), described in 1.8. Build that structure with your own styling.
6. When this spec is silent, choose the simplest option and record it in `DECISIONS.md`.
7. Never claim a feature works without running it. Report what was tested and what was not.

## 1. Product requirements

### 1.1 Problem
A data scientist with a traditional ML background wants to learn AI research, AI engineering and AI ops, and to get a full picture of fraud management and detection in consumer banking. They are not strong at math and have attention difficulties. Long pages and many choices cause them to stop.

### 1.2 Goals
- One obvious next action on every screen.
- Any unfamiliar math symbol or term can be understood **without leaving the sentence**.
- Every concept has a short version (about 4 minutes) with a quick self-check, and a deep dive for real understanding when the reader chooses it.
- Progress survives restarts and is easy to resume.
- The learner reaches the working projects of each track.
- Switching track never loses the place in the other one.

### 1.3 Non-goals
Multi-user support, authentication, cloud hosting, mobile apps, LLM chat tutor, running GPU training inside the app, leaderboards, streak pressure or guilt messaging.

### 1.4 The user
One person, on Windows with WSL2 or Linux (operating system unconfirmed, so support both), NVIDIA RTX 3070 Ti 8 GB, 32 GB RAM. The app itself must run without a GPU.

### 1.5 Focus design rules (these are requirements, not suggestions)
| Rule | Implementation |
|---|---|
| One card per screen | No infinite scroll; previous / next only |
| Show the point first | "Big idea" is visible at the top in larger type |
| Reveal in layers | Short version first; deep dive closed until asked; sources collapsed |
| Calm screen | No autoplaying animation, no pop-ups, no badges, no confetti |
| Visible progress | "Card 4 of 7 in this week" plus a thin bar |
| Easy restart | Home page shows one large **Continue** button |
| Time boxed | Optional 25-minute timer, off by default, gentle end message |
| Navigation on demand | Sidebar shows only the current group expanded; it can be collapsed; **focus mode** (key `f`) hides top bar and sidebar |
| Readable | Base font 19 px with A- / A+ control, line height 1.7, text column up to 820 px, light and dark themes, dyslexia-friendly font option |
| Motion | Respect `prefers-reduced-motion`; every animation has play, pause and step |

### 1.6 Features

**P0 (must have)**
- F16 Tracks: a two-option switch in the header. Home, path, glossary, projects and search follow the current track; the choice and the last card of **each** track are remembered.
- F1 Home: Continue button, core-path week, three course-of-action links (Read, Practise, Build).
- F2 Course and card pages for all cards, with covered lesson codes collapsed. The fraud course page groups cards under their Part headings.
- F3 **Hover glossary** (section 4).
- F4 Self-check: question, "Show answer" button, then "Got it" / "Review again".
- F5 Progress: per card `new | read | review | known`, last position, stored in SQLite.
- F6 Core path view per track, built from that file's "Core path" table.
- F7 Glossary page with filter by math or technical.

**P1 (should have)**
- F8 Interactive widgets: the 12 in section 5.2 first.
- F9 Review queue: cards marked "Review again" come back after 1, 3, 7, 21 days.
- F10 Search (SQLite FTS5) over titles, body, glossary and lesson codes.
- F11 Project checklists from each file's project ladder part, with tick state saved. Sections without checkboxes (such as the dataset table) are shown as reference text.
- F12 Private note per card.

**P2 (nice to have)**
- F13 Remaining widgets by family (section 5.3).
- F14 Export and import progress as JSON.
- F15 "Math reading mode": click a formula in a card to hear its plain-words reading with the browser speech API.

### 1.7 User stories and acceptance criteria
| Story | Accepted when |
|---|---|
| I return after a week and want to carry on | One click from home opens the exact card I left |
| I meet "KL divergence" and do not know it | Hover, tap or keyboard focus shows definition and example within 150 ms, without moving the page |
| I want to check I understood | Answer is hidden until I ask; my rating is saved |
| I want to look up a lesson code such as 05.03 | Search returns the card that covers it, labelled with the course |
| I get distracted | Focus mode leaves only the card and next/previous |
| I want to play with a concept | Widget works with mouse and keyboard and resets with one button |

### 1.8 Page layout (desktop first)
The earlier version showed each card in a small box that was hard to read. Use the whole screen.

```
+--------------------------------------------------------------------------------+
| [menu] Focus Path  [Track: AI v]  Engineering / E-09     [search] [A- A+] [theme]|
+----------------+---------------------------------------------------------------+
| Core path      |                                                               |
| Glossary       |      < AI Engineering          Card 9 of 19                    |
| Projects       |      E-09  Attention: each token looks at the others           |
|                |                                                               |
| PART 2         |      BIG IDEA  (large)                                        |
| v AI Eng  4/19 |      short explanation ...........................            |
|   . E-07 *     |      In practice / Math in plain words                        |
|   . E-08 *     |      [ Try it ]   -> lab panel, wider than the text           |
|  [. E-09 *]    |      Check: ...            [ Show answer ]                    |
| > AI Research  |      [ Got it ] [ Review again ]                              |
| > Inference    |                                                               |
|                |      [ Open deep dive (about 5 min) ]                         |
+----------------+---------------------------------------------------------------+
| AI Engineering        [ < ]   Inference 9/19   [ > ]        [done]   [ Next ]  |
+--------------------------------------------------------------------------------+
```

| Area | Requirement |
|---|---|
| Top bar | Menu button, app name, track switch, breadcrumb, search, text size, theme |
| Sidebar | 280 px. Links to Core path, Glossary, Projects. Cards grouped by course (AI track: M, E, R, I, S) or by Part (fraud track). Each group is collapsible with a done/total count. Each row: status dot, card ID, title (wraps to two lines at most), ⭐ for core. The current card is boxed and scrolled into view. Own scrollbar. Collapsed state is remembered |
| Main panel | Centred, up to 1120 px, on a slightly tinted page background |
| Text column | Up to 820 px inside the panel, base 19 px, line height 1.7, 1 em between paragraphs, headings clearly larger |
| Wide blocks | Labs, code blocks and tables may use up to 1040 px. Code does not wrap; it scrolls inside its box |
| Lab | "Try it" opens a large panel (at least 16:9 on desktop) below the short explanation, not a small box |
| Bottom bar | Fixed: course name, previous, "group n/total", next, done tick, **Next** button. Never covers content |
| Narrow screens | Below 900 px the sidebar becomes a drawer behind the menu button and the panel is full width |

Acceptance: at 1920×1080 the panel is at least 1000 px wide and body text renders at 19 px by default; at 1280×800 sidebar and text column fit without horizontal scroll; at 360 px nothing overflows.

### 1.9 The deep dive on a card page
- Closed by default, behind one button. Key `d` toggles it. A setting "always open deep dives" is stored in `state`.
- When open, show a row of section chips that jump to: How it works, Worked example, In code, When to use it, Common mistakes, Check yourself, Read for this card. Use only the sections the card has.
- **In code:** syntax highlighting with a vendored library and a **Copy** button. The app never runs this code.
- **Check yourself:** each question has its own hidden answer and a "Show answer" button. These do not change card status; only the main Got it / Review again buttons do.
- **Read for this card:** small text, links open in a new tab. Show "Written from general knowledge." exactly as written when that is the content.
- Returning to a card starts with the deep dive closed unless the setting says otherwise.

## 2. Technical requirements

### 2.1 Stack
- Python 3.11+, Flask 3, Jinja2 templates.
- `markdown-it-py` (tables enabled) for card markdown, with raw HTML disabled.
- SQLite through the standard `sqlite3` module (FTS5 for search).
- Vanilla JavaScript ES modules; SVG or Canvas for widgets. Plain CSS with custom properties.
- `pytest` for tests. `ruff` for lint.
- Run with `flask --app app run` and bind to `127.0.0.1` only. Debug mode off by default.

### 2.2 Layout
```
focus-path/
  content/learning_content.md
  content/fraud_content.md
  app/
    __init__.py          # create_app()
    content.py           # parser + glossary matcher (start from section 3.3)
    annotate.py          # adds glossary spans to rendered HTML
    db.py                # schema, queries, migrations
    routes/              # pages.py, api.py
    templates/           # base, home, course, card, path, glossary, projects, search
    static/css/  static/js/  static/js/widgets/  static/vendor/
  scripts/check_links.py
  tests/
  requirements.txt  README.md  DECISIONS.md  Dockerfile (P2)
```

### 2.3 Data model
```sql
CREATE TABLE progress (card_id TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'new',
  review_step INTEGER NOT NULL DEFAULT 0, due_at TEXT, updated_at TEXT NOT NULL);
CREATE TABLE state    (key TEXT PRIMARY KEY, value TEXT NOT NULL);  -- track, last_card:<track>, theme, font,
                                                   -- font_size, sidebar, deep_open
CREATE TABLE note     (card_id TEXT PRIMARY KEY, body TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE task     (task_id TEXT PRIMARY KEY, done INTEGER NOT NULL, updated_at TEXT NOT NULL);
CREATE VIRTUAL TABLE search USING fts5(ref, kind, track UNINDEXED, title, body);
```
`task_id` is a hash of project title plus checklist text (project titles differ between tracks), so reordering the file does not lose ticks. Content itself stays in memory, re-parsed at startup; the search table is rebuilt at startup.

### 2.4 Routes
| Route | Purpose |
|---|---|
| `GET /` | home of the current track |
| `GET /track/<key>` | switch track (`ai` or `fraud`), then go home |
| `GET /course/<key>` | cards of one course (`math`, `engineering`, `research`, `inference`, `systems`, `fraud`) |
| `GET /card/<id>` | one card |
| `GET /path` | core path by week |
| `GET /glossary` | all terms |
| `GET /projects` | checklists |
| `GET /search?q=` | results |
| `POST /api/progress` `{card_id, status}` | save rating |
| `POST /api/note` `{card_id, body}` | save note |
| `POST /api/task` `{task_id, done}` | tick |
| `GET /api/export`, `POST /api/import` | backup |

All POSTs: JSON only, validate `card_id` against parsed content, reject unknown status values, cap note length at 5,000 characters, and require a CSRF token (or check `Origin` equals the app's own origin). Set a Content-Security-Policy of `default-src 'self'`.

### 2.5 Quality bar
- Any page renders in under 200 ms on a laptop.
- WCAG 2.1 AA contrast; every control reachable by keyboard; visible focus ring.
- Widths from 360 px to desktop without horizontal page scroll (wide tables scroll inside their own box).
- Keyboard: `←` `→` cards, `space` show answer, `g` got it, `r` review, `d` deep dive, `b` sidebar, `f` focus, `/` search. Shortcuts are ignored while typing in a field. Arrow keys scroll a focused code block instead of changing card.

## 3. Content contract

### 3.1 Structure of both content files
| Block | How to recognise it |
|---|---|
| Intro and core path | Before `# Part 1`; table whose header starts `Week` |
| Part | `# Part N: Name` |
| Card | `### X-NN [⭐ ]Title` where X is M, E, R, I, S or F |
| Covered lessons | line `**Covers:**`, items separated by `; `, each `course code title` |
| Big idea | line `**Big idea:**` |
| Explanation | free paragraphs, tables, code fences |
| Practice | line `**In practice:**` (optional) |
| Math help | line `**Math in plain words:**` (optional) |
| Self-check | line `**Check:** question → *answer*` |
| Widget brief | line `> **Build this:** "Name". description` |
| Sources | line `**Free sources:**` with markdown links separated by `; ` |
| Deep dive | heading `#### Deep dive`, after all the lines above and before the card's closing `---` |
| Projects | under the `# Part N` heading that contains "project ladder": `## Title`, then `- [ ]` items |
| Glossary | under the `# Part N` heading that contains "Glossary": `- **Term** {type; aliases; scope=X} — definition. e.g. example` (scope optional) |
| Appendices | `# Appendix A` (lesson or topic index), `# Appendix B` (source table) |

### 3.2 Validation at startup
Fail with a clear message (file, card ID and field) if: a card lacks Big idea, Check or Covers; IDs repeat across files; a core-path table ID does not exist in its own file. Card text may mention cards of the other track; link those too.

| File | Cards | Core (⭐) | Covered items | Glossary terms |
|---|---|---|---|---|
| `learning_content.md` | 113 | 38 | 453 | 234 |
| `fraud_content.md` | 52 | 35 | 193 | 117 |

Deep dives: 113 in the AI file with 339 quiz questions, 52 in the fraud file with 156. Every card has one; fail startup if one is missing.

### 3.3 Reference parser and matcher
This code was run against both shipped content files. Call it once per file. Start from it.

```python
"""Reference parser and glossary matcher for the content files (one call per file)."""
import re
from pathlib import Path

COURSES = {"M": "ML Math", "E": "AI Engineering", "R": "AI Research",
           "I": "Inference Engineering", "S": "System Design",
           "F": "Fraud Management"}
CARD_RE = re.compile(r"^### ([MERISF]-\d\d) (⭐ )?(.+)$")
TERM_RE = re.compile(r"^- \*\*(.+?)\*\* \{(.*?)\} — (.+?) e\.g\. (.+)$")


def parse_deep(md):
    """Split a deep dive into titled sections; pull out its questions."""
    parts = re.split(r"^##### (.+)$", md, flags=re.M)[1:]
    sections = [(t.strip(), b.strip()) for t, b in zip(parts[::2], parts[1::2])]
    quiz = re.findall(r"^\d+\. (.+?) → \*(.+)\*$", dict(sections).get("Check yourself", ""), re.M)
    return sections, quiz


def parse_cards(text):
    cards = []
    blocks = re.split(r"(?=^### [MERISF]-\d\d )", text, flags=re.M)[1:]
    for block in blocks:
        block = block.split("\n---\n")[0].strip()
        block, _, deep = block.partition("\n#### Deep dive\n")
        block = block.strip()
        head, body = block.split("\n", 1)
        m = CARD_RE.match(head)
        card = {"id": m[1], "course": COURSES[m[1][0]], "core": bool(m[2]), "title": m[3]}
        covers = re.search(r"^\*\*Covers:\*\* (.+)$", body, re.M)[1]
        card["covers"] = covers.split("; ")
        card["big_idea"] = re.search(r"^\*\*Big idea:\*\* (.+)$", body, re.M)[1]
        check = re.search(r"^\*\*Check:\*\* (.+?) → \*(.+)\*$", body, re.M)
        card["check_q"], card["check_a"] = check[1], check[2]
        build = re.search(r'^> \*\*Build this:\*\* "(.+?)"\.? (.+)$', body, re.M)
        card["widget_name"], card["widget_brief"] = build[1], build[2]
        src = re.search(r"^\*\*Free sources:\*\* (.+)$", body, re.M)[1]
        card["sources"] = re.findall(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", src)
        explain = re.sub(r"^(\*\*Covers:|\*\*Big idea:|\*\*Check:|> \*\*Build this:|\*\*Free sources:).*$",
                         "", body, flags=re.M)
        card["body_md"] = re.sub(r"\n{3,}", "\n\n", explain).strip()
        card["deep_md"] = deep.strip()
        card["deep_sections"], card["deep_quiz"] = parse_deep(deep)
        cards.append(card)
    return cards


def parse_glossary(text):
    terms = []
    for line in text.splitlines():
        m = TERM_RE.match(line)
        if not m:
            continue
        fields = [f.strip() for f in m[2].split(";")]
        aliases = [a.strip() for a in fields[1].split(",") if a.strip()] if len(fields) > 1 else []
        scope = fields[2].removeprefix("scope=") if len(fields) > 2 else ""
        terms.append({"term": m[1], "type": fields[0], "aliases": aliases, "scope": scope,
                      "definition": m[3], "example": m[4]})
    return terms


def _pattern(form):
    body = re.escape(form)
    if form[0].isalnum():
        body = r"(?<![\w-])" + body
    if form[-1].isalnum():
        body += r"(?![\w-])"
    # acronyms and symbols keep their case; ordinary words ignore it
    exact = form.isupper() or not any(c.isalpha() and c.isascii() for c in form)
    return body if exact else f"(?i:{body})"


def build_matcher(terms):
    lookup = {}
    for t in terms:
        for form in [t["term"], *t["aliases"]]:
            lookup.setdefault(form, t)
    forms = sorted(lookup, key=len, reverse=True)
    regex = re.compile("|".join(f"({_pattern(f)})" for f in forms))
    return regex, [lookup[f] for f in forms]


def find_terms(plain_text, card_id, matcher):
    """Return (start, end, term) for the first hit of each term in one card."""
    regex, by_group = matcher
    seen, hits = set(), []
    for m in regex.finditer(plain_text):
        t = by_group[m.lastindex - 1]
        if t["scope"] and card_id[0] not in t["scope"]:
            continue
        if t["term"] not in seen:
            seen.add(t["term"])
            hits.append((m.start(), m.end(), t))
    return hits


if __name__ == "__main__":
    import sys
    text = Path(sys.argv[1]).read_text(encoding="utf-8")
    cards, terms = parse_cards(text), parse_glossary(text)
    matcher = build_matcher(terms)
    used, per_card = set(), []
    for c in cards:
        hits = find_terms(c["big_idea"] + "\n" + c["body_md"], c["id"], matcher)
        used.update(h[2]["term"] for h in hits)
        per_card.append(len(hits))
    print(f"cards={len(cards)} core={sum(c['core'] for c in cards)} terms={len(terms)}")
    print(f"terms_used={len(used)} hover_per_card_avg={sum(per_card)/len(per_card):.1f} max={max(per_card)}")
    print("deep=", sum(bool(c["deep_md"]) for c in cards),
          "deep_questions=", sum(len(c["deep_quiz"]) for c in cards),
          "with_code=", sum("In code" in dict(c["deep_sections"]) for c in cards),
          "with_sources=", sum("](http" in dict(c["deep_sections"]).get("Read for this card", "") for c in cards))
    print("lessons=", sum(len(c["covers"]) for c in cards))
    print("unused:", sorted(t["term"] for t in terms if t["term"] not in used))
```

### 3.4 Deep dive sections
Inside `#### Deep dive`, each section starts with `##### Title`, in this order:

| Title | Content | Present |
|---|---|---|
| How it works | paragraphs, lists, tables | always |
| Worked example | numbers, often a table | always |
| In code | one or more fenced Python blocks plus a short note | most cards |
| When to use it | a short paragraph or list | always |
| Common mistakes | bullet list | always |
| Check yourself | numbered lines `question → *answer*` | always |
| Read for this card | bullet list of links with what each covers, or the sentence "Written from general knowledge." | always |

The parser returns these as `deep_sections` (title, markdown) and `deep_quiz` (question, answer). Render "Check yourself" from `deep_quiz`, so answers stay hidden.

## 4. Hover glossary (the key feature)

**Per track:** build one matcher per content file and annotate a card only with its own track's glossary. The same word may be defined differently in each. Use a track-prefixed id in `data-term` (`fraud:precision`). The glossary page shows the current track.

**Behaviour**
- In rendered card text (Big idea, explanation, In practice, math, check question and answer, widget labels), underline with a dotted line the **first occurrence per layer** (once in the short version, once again in the deep dive) of each glossary term or alias.
- Show a popover on mouse hover (after 150 ms), on keyboard focus, and on tap or click. Close on `Esc`, outside click or blur. It must stay open while the pointer is inside it.
- Popover content: term, a tag "math" or "tech", one-line definition, "e.g." example, and a link to the glossary page. Under 60 words. No nested popovers.
- A header switch turns underlines off ("I know these"). A per-term "stop underlining this" button stores the choice.
- Math terms and technical terms use different underline colours **and** different tags, so colour is not the only cue.

**Matching rules**
- Longest form wins ("KV cache" before "cache").
- Ordinary words ignore case. All-capital acronyms (CAP, ANN, SLO) and symbols (Σ, σ, ∂) match case exactly.
- Letters, digits, `_` and `-` count as part of a word, so "rank" does not match inside "re-rank".
- `scope=` limits a term to cards whose ID starts with one of those letters.
- Never annotate inside code blocks, inline code, links, headings or an existing annotation.

**Implementation**
Render markdown to HTML, then walk **text nodes only** (use `html.parser` or `lxml`, never regex over raw HTML) and wrap matches:
```html
<button type="button" class="term term-math" data-term="kl-divergence"
        aria-describedby="popover">KL divergence</button>
```
Send all term data once as JSON; use one shared popover element with `role="tooltip"`, positioned to stay inside the viewport. Cache annotated HTML per card at startup.

**Symbol help inside formulas:** the same mechanism applies to symbols such as ∂, ∇, Σ, √d and ‖x‖. A formula line gets a "read it aloud" caption when the card has a "Math in plain words" line, shown directly under the formula.

**Tests:** "re-rank" not matched by "rank"; "cap requests" does not match "CAP"; only first occurrence per layer wrapped; nothing wrapped inside `<code>`; term outside its scope not wrapped; page still valid HTML.

## 5. Interactive learning widgets

### 5.1 Shared contract
```js
// static/js/widgets/<slug>.js
export function mount(root, options) { /* build UI inside root */ return { reset(), destroy() } }
```
Each widget has: a one-line instruction, at most 4 controls visible at once, a **Reset** button, a "What should I notice?" line that is revealed on click, text alternatives for graphics, and keyboard support. Load a widget only when the learner presses **Try it**. All numbers computed in the browser; label simulated values as "illustration, not a measurement".

### 5.2 First 12 widgets (P1), with exact behaviour

| Card | Slug | Controls | Computes and shows | Acceptance check |
|---|---|---|---|---|
| M-09 | `gradient-ball` | learning rate 0.01 to 1.2, start x, step, run | f(x)=(x−3)², path, loss chart | from x=0, η=0.1, one step gives x=0.6; η=1.1 diverges |
| M-12 | `base-rate-dots` | base rate, recall, false-positive rate | dot grid, precision = TP/(TP+FP) | 0.1%, 99%, 1% gives about 9% |
| M-15 | `eval-confidence` | correct and total for A and B | p ± 1.96√(p(1−p)/n) bars; "clear" or "cannot tell yet" | 40/50 gives 0.80 ± 0.11 |
| E-01 | `request-conveyor` | play, pause, step | template → tokens → model → probabilities → pick → loop | each stage reachable by step |
| E-07 | `sampling-playground` | temperature, top-k, top-p, sample 100 | softmax over editable scores | [2,1,0] at T=1 gives 0.67, 0.24, 0.09 |
| E-08 | `rag-xray` | choose question, chunk size, k | keyword-overlap scoring over a bundled toy corpus; prompt preview | retrieved chunks and scores visible |
| E-09 | `attention-lines` | click word, causal mask toggle, head 1 or 2 | hand-authored weight matrices for one sentence | weights in each row sum to 1; mask zeroes future |
| E-12 | `kv-cache-meter` | layers, KV heads, head size, bytes, tokens, users, weights GB | 2·L·H·D·B·T·U; 8 GB bar | 32, 8, 128, 2, 8000, 1 gives about 1 GB |
| R-02 | `backprop-graph` | w, x, y, next step | forward values then gradients, node by node | w=2,x=3,y=5 gives dL/dw=6 |
| R-20 | `lora-builder` | matrix size, rank | full vs 2·n·r parameters | 4096, 16 gives 131,072 |
| I-02 | `will-it-fit` | GPU preset, parameters, bits, context, per-token KB | memory bar; ceiling = bandwidth ÷ weight bytes | 608 GB/s and 2.5 GB gives about 240 tok/s |
| I-09 | `token-timeline` | TTFT, TPOT, output tokens | ruler; E2E = TTFT + TPOT·(n−1) | 0.5 s, 20 ms, 200 gives about 4.5 s |

Put each formula in a pure function and unit-test it (a tiny JS test page is enough, or mirror the function in Python).

### 5.3 All other cards: reusable widget families (P2)
Do not write a one-off widget for every card. Build these six, each driven by a small JSON file in `static/widgets-data/<card-id>.json`:

| Family | What it does | JSON needs |
|---|---|---|
| `calc` | sliders and a formula with a bar or number | inputs, formula id, unit |
| `steps` | step through a flow diagram with captions | nodes, edges, ordered captions |
| `drag` | draggable points or arrows on a 2D canvas | shapes, computed readouts |
| `compare` | two or three options side by side with bars | options, metrics, notes |
| `sort` | put items in order or into buckets, instant feedback | items, correct answer, reasons |
| `scenario` | choose an action, see the consequence | nodes with choices and outcomes |

If a card has no JSON yet, show its "Build this" text in a box titled "Lab idea" (no dead button). The mapping for every card of both tracks is in Appendix W. Formulas come from a fixed registry in code; **never `eval` strings from JSON**.

### 5.4 Six fraud widgets (after 5.2)
All data is synthetic and bundled with the app. These teach defence and trade-offs; they never show how to carry out a fraud.

| Card | Slug | Controls | Computes and shows | Acceptance check |
|---|---|---|---|---|
| F-10 | `follow-the-money` | play, step, freeze a node | money moving across accounts; amount still recoverable; pass-through ratio | Rp20m in and Rp19.8m out gives 99% |
| F-20 | `rule-lab` | pick conditions and amount limit, two rules | alerts, precision, unique catch, overlap on a bundled table | a rule with 20 frauds, 18 also caught by the other, shows unique catch 2 |
| F-23 | `rare-fraud` | fraud rate, genuine sampling rate β, model score p | accuracy of "never fraud"; corrected probability β·p/(β·p−p+1) | rate 0.1% gives accuracy 99.9%; β=0.1, p=0.5 gives 0.09 |
| F-24 | `alert-budget` | reviews per day | precision, recall, value detection rate on a scored fixture | 60 of 100 frauds worth Rp300m of Rp1bn gives recall 60%, value 30% |
| F-25 | `policy-tuner` | amount, probability, check cost, effectiveness | benefit p·A·e against cost; approve or check | cost 5,000, e=0.8, p=0.001: Rp10m checks, Rp100k approves |
| F-30 | `latency-budget` | time per stage, one failure toggle, fail open or closed | total against budget; what happens to the payment | 60+10+30+50 of 200 ms leaves 50 |

## 6. Pages
All pages use the shell in 1.8 (top bar, sidebar, main panel). The bottom bar appears on card pages.

| Page | Main panel |
|---|---|
| Home | Week of the core path, one large **Continue** button, Read / Practise / Build links, cards due for review |
| Course | Cards of one group as a readable list with status |
| Card | As drawn in 1.8 |
| Core path | Weeks with their cards and progress |
| Glossary, Projects, Search | Same width and type sizes as a card |

Visual direction: quiet, high contrast, one accent colour, generous white space, system fonts. No decoration that competes with the text.

## 7. Link checker
`scripts/check_links.py` reads Appendix B, card sources and deep dive source links in both files, sends a HEAD (then GET) request per unique URL with a 15 s timeout and polite delay, and writes `link_report.md` with OK, redirected, failed. It runs manually, never at app startup. Addresses marked "check" in Appendix B were written from prior knowledge: **run this once and report failures to the user** before calling the app done. Do not silently replace a link; propose replacements.

## 8. Testing
- Parser: counts in 3.2 for both files; malformed card raises a clear error; no deep dive text leaks into `body_md`.
- Layout: the acceptance checks in 1.8, run in a real browser at 1920×1080, 1280×800 and 360 px.
- Deep dive: closed on load; `d` toggles; quiz answers hidden until asked; Copy gives the exact code; sidebar highlights the current card.
- Tracks: switching keeps each track's last card; an F card never uses an AI definition and the reverse; search results are labelled by track.
- Glossary: cases in section 4.
- Routes: every card of both tracks returns 200; unknown ID returns 404; bad POST returns 400; cross-origin POST is rejected.
- Progress: review intervals 1, 3, 7, 21 days; "Got it" clears the due date.
- Manual: keyboard-only walk through one card; 360 px width; reduced motion; dark theme.

## 9. Milestones
| # | Deliver | Done when |
|---|---|---|
| 1 | Parser, validation, tests | counts match |
| 2 | Page shell (1.8), home, course, card, deep dive, path pages | all cards readable; layout checks pass |
| 3 | Hover glossary | section 4 tests pass |
| 4 | Progress, self-check, review queue | survives restart |
| 5 | Search, glossary page, projects | lesson-code search works |
| 6 | 12 AI widgets, then 6 fraud widgets | acceptance checks pass |
| 7 | Focus mode, themes, accessibility pass, link check, README | quality bar met |

Upgrading an existing app: parser and tests first, then layout, then deep dive, then search and glossary.

**README must include:** setup on Linux and WSL2, run command, how to edit content, how to back up `progress.db`, known limits.

## 10. Definition of done
All P0 and P1 features work, tests pass, the link report has been shared, and the README lets a new user run the app with three commands.

---

## Appendix W: widget for every card

The full behaviour of each is the card's "Build this" line in its content file.

| Card | Title | Widget name | Build as |
|---|---|---|---|
| M-01 | Sets: the language of "which things" | Venn playground | drag |
| M-02 | Logic: true, false and "if... then" | Truth-table toggler | sort |
| M-03 | Linear systems: many equations at once | Grid warper | drag |
| M-04 | Vectors, matrices and spaces | Span explorer | drag |
| M-05 | Eigenvectors and spectral decomposition | Stubborn arrows | drag |
| M-06 | Dot product, norms and projection | Shadow lamp | drag |
| M-07 | Curvature and SVD: finding what matters most | Image compressor | calc |
| M-08 | Least squares, linear regression and PCA | Best line | drag |
| M-09 | Derivatives and gradients | Ball on a hill | own widget (5.2) |
| M-10 | Jacobians and matrix calculus | Sensitivity table | calc |
| M-11 | Integration and optimization | Slice adder | calc |
| M-12 | Probability and Bayes | 1000 dots | own widget (5.2) |
| M-13 | Distributions and moments | Shape lab | drag |
| M-14 | Joint variables, covariance and correlation | Correlation dial | drag |
| M-15 | Sampling, likelihood and confidence intervals | Eval confidence | own widget (5.2) |
| E-01 | What AI engineering is, and one model call end to end | Life of a request | own widget (5.2) |
| E-02 | Embeddings: meaning as coordinates | Meaning map | steps |
| E-03 | Storing and compressing vectors | Memory calculator | calc |
| E-04 | Vector search and indexes | Hop through the graph | steps |
| E-05 | From query to result, inside a vector database | Retrieval funnel | sort |
| E-06 | What an LLM does and how it learns | Guess the next word | steps |
| E-07 | Generating text and making a model useful | Sampling playground | own widget (5.2) |
| E-08 | Retrieval-augmented generation (RAG) | RAG X-ray | own widget (5.2) |
| E-09 | Attention: each token looks around | Who looks at whom | own widget (5.2) |
| E-10 | Position and the transformer block | Block stack explorer | steps |
| E-11 | Trace the shapes | Shape tracer | calc |
| E-12 | The KV cache | Cache meter | own widget (5.2) |
| E-13 | Paged attention and FlashAttention | Tetris memory | compare |
| E-14 | Mixture of experts | Router | compare |
| E-15 | Smaller and sparser: quantization, distillation, sparse attention | Three diets | compare |
| E-16 | Speculative decoding and picking the right optimisation | Bottleneck doctor | compare |
| E-17 | Reasoning models and chain of thought | Branching solver | compare |
| E-18 | Tool use and diagnosing failures | Tool call replay | steps |
| E-19 | Agents, context engineering and MCP | Agent control room | steps |
| R-01 | Functions, derivatives and the chain rule | Gear train | steps |
| R-02 | Backpropagation | Graph rewind | own widget (5.2) |
| R-03 | Entropy, cross-entropy and KL divergence | Surprise sliders | calc |
| R-04 | Vectors, matrices, SVD and moving averages | Noise smoother | calc |
| R-05 | The four operations behind everything | Broadcast stretcher | compare |
| R-06 | PyTorch: creating and combining tensors | Tensor sandbox | calc |
| R-07 | PyTorch: reshaping, slicing, joining | Shape puzzle game | sort |
| R-08 | TensorFlow 1: basics and convolutional networks | Filter slider | steps |
| R-09 | TensorFlow 2: transfer learning | Freeze-o-meter | steps |
| R-10 | TensorFlow 3: looking inside and fooling models | Fool the classifier | compare |
| R-11 | TensorFlow 4: hardware, data pipelines, search and sequences | Pipeline race | steps |
| R-12 | Build a neural network from scratch | Network playground | drag |
| R-13 | Training stability: RMSNorm, learning-rate schedules, Adam | Optimizer race | compare |
| R-14 | Attention and GPT from scratch | Watch it learn | compare |
| R-15 | Reinforcement learning basics and policy gradients | Grid world | steps |
| R-16 | DQN, PPO, GRPO and GSPO | Clip window | compare |
| R-17 | Modern LLM architectures from scratch | Spot the difference | compare |
| R-18 | Bonus: batch shape, SwiGLU and tiny recursive models | Budget splitter | calc |
| R-19 | Fine-tuning: why and when | Which lever? | sort |
| R-20 | LoRA and QLoRA | Adapter builder | own widget (5.2) |
| R-21 | Data preparation and training settings | Dataset inspector | scenario |
| R-22 | Evaluation and deployment of a fine-tuned model | Error board | sort |
| R-23 | MLOps: foundations, Git and clean Python | Reproduce me | scenario |
| R-24 | MLOps: data versioning, pipelines and experiment tracking | Pipeline dominoes | steps |
| R-25 | MLOps: CI/CD, Docker and serving an API | Deploy conveyor | steps |
| R-26 | MLOps: the training pipeline components | Data gate | steps |
| R-27 | MLOps: Kubernetes, monitoring and the capstone | Ops dashboard | scenario |
| R-28 | Do research: code, write and publish | Experiment planner | scenario |
| I-01 | Inference, the stack and the levels of the craft | Layer cake | steps |
| I-02 | The math of memory, throughput and speed-up | Will it fit, how fast | own widget (5.2) |
| I-03 | Probability, sampling and benchmark statistics | Latency hose | compare |
| I-04 | Set up your workbench | Compatibility checklist | sort |
| I-05 | Run your first open model | Token splitter | calc |
| I-06 | Serve it over HTTP, reproducibly | Request lanes | steps |
| I-07 | Trace the forward pass and write the generation loop | Loop stepper | steps |
| I-08 | Why generation recomputes work, and building a KV cache | Recompute counter | steps |
| I-09 | Latency and throughput metrics, SLOs and goodput | Token timeline | own widget (5.2) |
| I-10 | Capacity: find the breaking point | Load ramp | calc |
| I-11 | Continuous batching and paged attention | Bus seats | steps |
| I-12 | Chunked prefill and prefix caching | Prefix tree | compare |
| I-13 | Quantization in practice | Bit crusher | compare |
| I-14 | Profiling and the roofline model | Roofline plot | compare |
| I-15 | Kernels: Triton and FlashAttention | Tile marcher | steps |
| I-16 | Compilation: torch.compile and CUDA graphs | Fuse the trips | steps |
| I-17 | Advanced speculative decoding | Guess and check | steps |
| I-18 | Choosing a serving runtime | Runtime picker | sort |
| I-19 | Distributed execution | Split screen | compare |
| I-20 | Serving mixture-of-experts models | Hot spots | compare |
| I-21 | Separate prefill and decode | Two kitchens | steps |
| I-22 | Serving many LoRA adapters | Hat rack | steps |
| S-01 | Start with requirements, then estimate | Napkin calculator | calc |
| S-02 | Keep it as simple as possible | Grow the system | sort |
| S-03 | APIs and protocols | Contract breaker | scenario |
| S-04 | Surviving failure and load | Retry storm | scenario |
| S-05 | Relational design and indexing | B-tree walk | sort |
| S-06 | Transactions, recovery and schema change | Two tellers | compare |
| S-07 | Choosing NoSQL and partitioning | Hash ring | drag |
| S-08 | IDs, pagination and Bloom filters | Bit board | sort |
| S-09 | Caching | Shelf space | compare |
| S-10 | Consistency and replication | Split network | steps |
| S-11 | Consensus, leaders, locks and discovery | Raft theatre | steps |
| S-12 | Storage engines: from a file to a log | Append tape | steps |
| S-13 | LSM trees | Flush and merge | steps |
| S-14 | Object storage and durability | Find my file | steps |
| S-15 | Async work, queues and streams | Job belt | steps |
| S-16 | Workflows, triggers and fan-out | Workflow graph | steps |
| S-17 | Keyword search and ranking | Index builder | sort |
| S-18 | Query understanding, evaluation and the search pipeline | Rank judge | calc |
| S-19 | Counting at scale and sketches | Estimate versus truth | calc |
| S-20 | Time windows and percentiles | Bucket belt | steps |
| S-21 | Real-time delivery and social feeds | Three pipes | compare |
| S-22 | Geo search, matching and recommendations | Ray caster | drag |
| S-23 | Media, files and CDNs | Chunk sync | compare |
| S-24 | Observability, SLOs and incidents | Trace waterfall | scenario |
| S-25 | Safe change, recovery, security and limits | Rate window | scenario |
| S-26 | Design walkthroughs: services and data | Design board | sort |
| S-27 | Design walkthroughs: products | Hard part first | scenario |
| S-28 | Design walkthroughs: media and operations | Ten-minute drill | sort |
| S-29 | Real engineering stories | Incident replay | scenario |
| F-01 | What counts as fraud | Sort the case | sort |
| F-02 | The fraud lifecycle | Break the chain | steps |
| F-03 | Indonesia's payment rails and channels | Money race | compare |
| F-04 | Who loses, who pays, and the friction trade-off | The seesaw | calc |
| F-05 | Application fraud and synthetic identity | Spot the cluster | drag |
| F-06 | Account takeover | Timeline alarm | steps |
| F-07 | Social engineering: phishing, calls and impersonation | Red flag hunt | scenario |
| F-08 | Malicious apps on the phone | Permission check | scenario |
| F-09 | Authorised scams | Two views | compare |
| F-10 | Mule accounts | Follow the money | own widget (5.4) |
| F-11 | Card fraud | Burst detector | calc |
| F-12 | QR and merchant fraud | Peer compare | compare |
| F-13 | First-party fraud | Good then gone | scenario |
| F-14 | Insider and third-party fraud | Four eyes | scenario |
| F-15 | Transaction and behaviour features | Feature builder | calc |
| F-16 | Device and session signals | Device web | steps |
| F-17 | Behavioural biometrics | Rhythm compare | compare |
| F-18 | Identity verification: eKYC and liveness | Onboarding gates | compare |
| F-19 | Shared intelligence | Network effect | compare |
| F-20 | Rules and rule engines | Rule lab | own widget (5.4) |
| F-21 | Supervised models for fraud | Model duel | compare |
| F-22 | Labels: late, missing and biased | Fog of labels | steps |
| F-23 | Class imbalance | Dot sea | own widget (5.4) |
| F-24 | Evaluating a fraud system | Alert budget | own widget (5.4) |
| F-25 | Cost-based decisions and thresholds | Policy tuner | own widget (5.4) |
| F-26 | Anomaly detection | Odd one out | sort |
| F-27 | Graph analytics | Ring finder | drag |
| F-28 | Graph neural networks | Pass the message | steps |
| F-29 | Sequence and deep models | Shuffle test | compare |
| F-30 | Real-time decision architecture | Latency budget | own widget (5.4) |
| F-31 | Explanations and reason codes | Why this alert | steps |
| F-32 | Monitoring, drift and model governance | Drift radar | steps |
| F-33 | Fairness and customer harm | Who gets flagged | calc |
| F-34 | Actions and friction | Pick the response | scenario |
| F-35 | Alerts, triage and investigation | Triage desk | sort |
| F-36 | Response and recovery: the first hour | Chase the money | scenario |
| F-37 | Measuring the fraud programme | Scorecard | calc |
| F-38 | Team, roles and capacity | Queue simulator | calc |
| F-39 | Customers: education, communication and complaints | Difficult call | scenario |
| F-40 | Business case and vendor choice | Invest one | compare |
| F-41 | Indonesia: OJK's anti-fraud strategy | Pillar sorter | sort |
| F-42 | Indonesia: payments, consumer protection and AML | Obligation map | steps |
| F-43 | Personal data and AI governance | Data minimiser | compare |
| F-44 | Southeast Asia: who pays for scams | Who pays | scenario |
| F-45 | Global reference points | Incentive dial | calc |
| F-46 | How attackers use AI | Signal survival | compare |
| F-47 | Defending verification against deepfakes | Layer defence | compare |
| F-48 | The LLM investigation assistant | Case copilot | steps |
| F-49 | LLMs as detection helpers | Report tagger | scenario |
| F-50 | Testing and securing LLMs in fraud work | Injection trap | scenario |
| F-51 | Design drill: protecting instant transfers | Design board | sort |
| F-52 | Case stories | Incident replay | scenario |
