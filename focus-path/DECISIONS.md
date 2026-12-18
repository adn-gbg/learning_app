# Decisions

Choices the build spec does not cover, or where it needed a change. Newest at the bottom.

## Environment
- No system Python or Node on this machine. Development uses a uv-managed Python 3.14 venv in `.venv/`. The spec says Python 3.11+; the code avoids anything newer than 3.11.
- Files are always opened with `encoding="utf-8"`. Windows defaults to cp1252 and the content has symbols such as Σ and ∂.

## Content parsing (milestone 1)
- Start from the reference parser in spec 3.3, with clear errors naming card id and field instead of `TypeError`.
- A card body is split into paragraphs. A paragraph starting `**In practice:**` or `**Math in plain words:**` becomes its own section. Any other paragraph stays in the explanation, including one that follows a marker paragraph (the GQA note in E-12, "On your card" in R-20). Order inside the explanation is kept.
- Glossary matching: a term's own name wins over another term's alias. The reference matcher hid "expected value" and "standard deviation" behind aliases of E[x] and σ. Where two terms still share one alias ("expectation"), the term defined first wins. See CONTENT_ISSUES.md.
- Glossary ids are slugs of the term name; pure symbols use code points (`Σ` becomes `sym-3a3`). Ids are what "stop underlining this" stores, so they must not depend on file order.
- Course keys for `/course/<key>`: M=math, E=engineering, R=research, I=inference, S=systems.
- The ⭐ in a card heading marks a core card. The UI shows a text label "Core" with a plain star glyph, not an emoji.

## Pages (milestone 2)
- No sidebar. The course page lists the cards, the card page links back to it. Less on screen; focus mode (milestone 7) hides the header only.
- Next and Previous follow the way you came in: from the core path (`?via=path`) they walk the 35 path cards week by week; otherwise they walk the course. Position text is "Card 4 of 6 in week 2" or "Card 4 of 19".
- The last card opened is saved by `GET /card/<id>` itself (keys `last_card`, `last_via` in `state`). Continue on Home opens exactly that card.
- Home "Week N of 8" is the week of the Continue card, or week 1 before anything is opened.
- Read / Practise / Build links on Home are added when Practise (review queue) and Build (projects) exist, so there are no dead links.
- Progress bar is a `<progress>` element. The spec's `default-src 'self'` policy blocks inline `style=` attributes.
- `POST /api/setting {key, value}` saves theme (and later underline settings). Not in the spec's route list; needed because the theme is stored in SQLite so the first paint is already correct.
- POST protection: JSON body and an `Origin` header equal to the app's own origin (403 otherwise).
- "Lab idea" box shows the Build this text on every card until real widgets exist (milestone 6).
- Answer reveal is a native `<details>` element: works with keyboard and without JavaScript.

## Hover glossary (milestone 3)
- Annotation reads the HTML with `html.parser` and rewrites it tag by tag; only text nodes are searched. Startup renders and annotates all 113 cards in about 0.4 s and keeps the result.
- The reference matcher tried one 460-way regular expression at every character (about 80 ms per card, 9 s at startup). It is replaced by a lookup on the first letter, tried only at word starts. Rules and results are the same (longest form first, same case and word-boundary patterns).
- "First occurrence per card" is counted in the order the page shows things: Big idea, explanation, In practice, math, Lab idea, then the check question and answer.
- A term is never found across two text nodes (for example "KV **cache**" with only the second word in bold).
- Only the terms used on a card are put on the page (a JSON block of about 6 terms), not all 234.
- The one shared popover (`role="tooltip"`) is a `span` that is moved to sit right after the term while open. Tab then reaches its link and button naturally and a screen reader reads it in place. It is `position: fixed`, so it cannot shift the page.
- Hover opens after 150 ms. Keyboard focus and tap or click open at once. Closing: Esc (focus returns to the term), click or tap outside, focus leaving both term and popover, or the pointer leaving both for 200 ms (unless the keyboard is there).
- Math terms: dashed brown underline and the tag "math". Tech terms: dotted blue underline and the tag "tech".
- "I know these" is a checkbox in the Settings menu, saved as `state.terms`. Off means the card is shown from the unannotated HTML. "Stop underlining this" saves a list in `state.hidden_terms`; the server skips those terms. Settings shows a count and "Underline them again".
- Extra routes: `POST /api/hidden-term`, and a plain `GET /glossary` page (the popover links to it; a dead link would be worse). Search and filters come in milestone 5.
- Not handled: "‖" is an alias of "‖x‖", so in "‖a‖" only the first bar is underlined.

## Progress and review (milestone 4)
- Status moves: opening the answer sets a new card to `read`; "Got it" sets `known` and clears the due date; "Review again" sets `review` and a due date. Reading never lowers a rated card.
- Review schedule: the 1st "Review again" is due in 1 day, then 3, 7, 21 and 21 for any further repeats. "Got it" restarts the schedule. Dates are the computer's local calendar day.
- The answer and the two rating buttons live inside one `<details>`: no JavaScript is needed to reveal them. Keys: space shows the answer, `g` and `r` rate (only once the answer is open).
- Review mode (`/review`, card links with `?via=review`): Next opens another due card; when none are left it says "Back to review". A rated card leaves the list at once.
- Home shows "N cards due for review" only when N is above zero. Read, Practise and Build links: Build is added with the projects page (milestone 5).
- `POST /api/progress` accepts `new`, `read`, `review`, `known`; anything else is a 400.
- `start.bat` (project folder): double-click to run. If the Python environment is missing or broken it builds one (uses uv if present, otherwise python -m venv), copies packages instead of hard-linking them because OneDrive folders do not allow hard links, opens the browser and starts the server. Set `FOCUS_PATH_NO_BROWSER=1` to skip opening the browser.
- Narrow screens: brand and Settings on one row, the links on a second.

## Search, projects, notes (milestone 5)
- Search (`/search`, key `/`) covers three kinds: cards, lessons and glossary terms, in an SQLite FTS5 index rebuilt at startup. Each typed word is quoted as a prefix phrase, so "kv ca" finds "KV cache" and operator characters cannot break the query. Ranking weights: id 5, body text 1, title 8. Lesson hits show the card they belong to.
- Projects (`/projects`): each project shows goal, done-when, if-stuck, its cards and a checklist. Checkbox state is saved per task. A task id is the first 16 characters of sha1(project title + task text), so editing a task's wording makes it a new unchecked task; this is stated here so it is not a surprise.
- Markdown inside project text (bold, code) is rendered with the same renderer as cards; raw HTML stays off.
- Notes: one private note per card, saved automatically 700 ms after typing stops, at most 5000 characters. An empty note removes the row.
- Glossary underlines appear only on card pages, not on projects or search results.
- Narrow screens: five links in the header wrap onto a second row.

## Widgets (milestone 6)
- Each widget is `static/js/widgets/<slug>.js` with `mount(root, options)` returning `{reset, destroy}`, plus its pure formulas as named exports. `kit.js` builds the shared frame (one instruction, controls, picture, spoken readout, Reset, "What should I notice?"). `loader.js` imports a widget only when "Try it" is pressed. `app/widgets.py` maps card ids to slugs.
- Pure functions are tested by importing the module in the browser (no Node here), with each spec 5.2 acceptance value as a test.
- "At most 4 controls visible": cards with more (E-12 has 7, I-02 has 5) show 4 and keep the rest under "More settings". Defaults are the acceptance values so the check number is on screen at once.
- Bars use `<progress>` and pictures use SVG attributes, because the CSP forbids inline styles.
- Arrow keys, `g` and `r` are ignored while focus is inside a widget (they would move a slider or rate the card).
- Sampling playground uses three words with scores [2, 1, 0] so the acceptance value (0.67, 0.24, 0.09) is what the learner sees. Scores are editable under "Edit the scores".
- I-02 defaults to a 5 billion parameter model at 4 bits (2.5 GB) to match the spec's check. The content text says a 4B model is "about 2.5 GB", which includes some overhead; the widget does not add any. GPU presets are approximate public figures.
- E-09 attention matrices and E-01 probabilities are hand-written, labelled "Illustration, not a measurement".
- E-08 scores chunks by shared keywords, as the spec says. It shows the prompt but not a generated answer or sentence-to-chunk links from the card's longer Build text.
- R-20 shows parameter counts and share, not the VRAM estimate in the card's Build text (the spec table asks for counts only).
- Found while building: a browser snaps a slider's value to the nearest step when `value` is set before `min` and `step`. `kit.js` sets `value` last, and a test checks every slider against its label.

## Focus mode, font, accessibility, link check (milestone 7)
- Focus mode (key `f`, or Settings) hides the header and leaves a thin bar: "Leave focus mode (f)" and an optional "Start 25 minute timer". The timer only counts down and shows text at the end: no sound, no pop-up. It is off until pressed and stops when focus mode ends. Focus mode is remembered (`state.focus`). The `f` key is ignored while typing in a field.
- Font option: "Easier to read" uses Atkinson Hyperlegible (SIL OFL 1.1, files and licence in `app/static/vendor/atkinson/`), chosen over OpenDyslexic because it was designed for legibility and its licence is permissive. Fonts are served from this app, never from a CDN.
- Contrast: `tests/test_contrast.py` checks every text and button colour pair, light and dark, for at least 4.5 to 1. All pass. Reduced motion is handled in the CSS (no animation or smooth scroll when the device asks for less).
- "Works with the network off" is checked as "no page asks for anything outside this app" (a browser test over every page type and a widget). The network itself was not switched off.
- Link checker: `scripts/check_links.py` uses only the standard library, HEAD then GET, 15 s timeout, 0.5 s pause. It has a fourth outcome, "blocked", for links that this company network sends to a web-filter notice page (that page returns 200, so it would otherwise look fine). It writes `link_report.md` (not in git) and changes nothing.

## Two tracks (version 2, milestones 1 to 5 re-done for the fraud track)
- Spec "already built from v1" path was followed: the code and `progress.db` were kept. Before starting, the state was committed (`95e8b93`) and `progress.db` was copied to `backups/` (not in git).
- A track is `ai` or `fraud`. `Content(text, track_key)` reads one file; `AllContent` holds both and checks that card ids do not repeat across files. A card's track comes from its letter (F is fraud, the rest are AI), so `/card/<id>` needs no track in the address.
- Errors on start name the file, the card and the field. A card whose letter does not belong to the file's track is an error.
- The core path is the table whose header starts with `Week`, not the first table with numbers: the fraud file has a "Course map" table with rows that start `| 01 |` and the first version's pattern would have read them as weeks. The text in brackets in the heading ("about 6 weeks at 30 to 45 minutes a day") and the line right after the table are read from the file and shown on the path page. The AI path page used to say "About 8 weeks..." in the template; that is now taken from the file.
- Projects and the glossary are found by words in the part heading ("project ladder", "glossary"), not by part number.
- Course page: the AI courses are one part each, so they look as before (the part's intro under the title). The fraud course has eight parts and the page groups its cards under "Part N: name" headings. The part's intro line (only Part 6 has one) shows under its heading.
- Card mentions ("F-10", "E-08") in any card text become links, across tracks. Done on the rendered HTML, text nodes only, never inside code, links or headings. A mention of a card that does not exist stays plain text.
- Glossary ids are `track:slug` (`fraud:precision`, `ai:kl-divergence`). Each card is annotated with its own track's glossary only. Fourteen words are defined in both glossaries (precision, baseline, agent, RAG...); each track shows its own meaning.
- Opening a card or a course of the other track (for example from the "E-08" link in a fraud project) switches the stored track. Otherwise the header would say AI while you read a fraud card, and Continue would save the wrong place.
- `GET /track/<key>` switches track and redirects. It changes state on a GET because the spec lists it that way; the only effect is the track choice.
- State keys: `track`, `last_card:<track>`, `last_via:<track>`. On start, version 1's `last_card` and `last_via` are renamed to the `:ai` versions, and old hidden-term ids get the `ai:` prefix. This is not in the spec's list, but without it Continue would have lost your place. The search table is dropped and re-created when it has no `track` column. Progress, notes and ticks are untouched, and starting twice changes nothing more.
- Review follows the current track. The home page adds one quiet line when the other track has cards due ("2 more due in the Fraud track") so nothing is forgotten, and Next in review mode walks only the cards of that track.
- Search follows the current track and says so ("3 results in the Fraud track"). Each hit carries its track. A lesson code such as 05.03 exists in every course, so searching both tracks at once would bury the answer. When a search finds nothing, a link offers the other track if it has matches.
- Projects show the current track's. A project card list may name cards of the other track (the fraud investigator assistant uses E-08, E-18, E-19); those are listed and linked. Task ids are unchanged (sha1 of title and text), so existing AI ticks still match.
- The fraud "Datasets" section has no checkboxes, so it is shown as reference text in a collapsed box under the projects, like the AI "Starting kit".
- Header: a two-option pill switch next to the name, the current track filled and bold (so colour is not the only cue). On a 360 px screen it sits on the first row with Settings.

## Six fraud widgets (spec 5.4)
- Same contract as the AI widgets (one instruction, at most four controls shown, Reset, "What should I notice?", text alternatives, loaded only after "Try it"). Defaults are the spec's acceptance values so the check number is on screen at once. All data is made up and bundled in the widget file; the pictures and wording teach how a bank detects and stops fraud, not how to commit it.
- F-10 `follow-the-money`: five accounts, three hops, money in millions of rupiah. Each mule keeps 1% and passes on 99%, so Mule 1 shows 99% for Rp20m in and Rp19.8m out. Freezing an account stops what reaches it from then on; "recoverable" is money still sitting in accounts, and "gone" is what reached the cash-out. A freeze made at step s affects hops after step s, so it is the speed of the freeze that decides how much is saved. The diagram runs top to bottom so it stays readable at 360 px. Play stops at the end and does not loop.
- F-20 `rule-lab`: a bundled table of 944 payments built from exact group counts (not random), so the two starting rules reproduce the card's example: rule A flags 200 alerts with 20 fraud (precision 10%) and 18 of those 20 are also caught by rule B, so A's unique catch is 2. Rule B flags 54 alerts with 24 fraud. Conditions: new payee, new device, night time (under "More settings") and an amount limit. One "Rule to edit" selector keeps the visible controls at four.
- F-23 `rare-fraud`: three sliders. The fraud rate is a log scale from 10% to 0.01% (the slider holds the exponent). The precision bar uses a fixed example model (catches 80%, flags 1% of genuine payments) and says so; the spec only fixes the accuracy of "never fraud" and the correction formula, both checked.
- F-24 `alert-budget`: 2,000 scored cases ranked by a made-up model, with 100 frauds worth Rp1bn. The top 300 hold 60 small frauds worth Rp300m; the other 40 are larger and ranked lower (Rp700m). At 300 reviews a day the widget therefore shows recall 60% and value detection 30%, as on the card.
- F-25 `policy-tuner`: follows the spec's controls (amount, probability, check cost, effectiveness), not the card's "two sliders split scores into three bands". Benefit is p x amount x effectiveness. It also shows the break-even amount. Treated as exact maths, so it has no "Illustration" footnote.
- F-30 `latency-budget`: four stages (60, 10, 30, 50 ms) against a 200 ms budget. Visible: features time, model time, "Model service is down", and fail open or fail closed. Rules and network times are under "More settings". Bars are `<progress>` rows, not a picture, so nothing overlaps on a phone.

## Link edits (after the learner's approval)
- Replaced only web addresses, in both the original files and the app's copies, so they stay identical. The MCP address was kept because its redirect target holds a release date. One label was changed because its page no longer exists (OWASP phishing became MDN phishing). Unchanged text was checked line by line.


## Version 3: deep dives, new page layout (spec v3)
Followed "Already built from v1 or v2? Upgrade, do not rebuild". Before starting, the state was committed (`551f679`) and `progress.db` was copied with SQLite's backup call to `backups/progress.v2.<time>.db` (not in git). The learner's rows were not touched: no schema change was needed, only new `state` keys.

### Content and parser
- Both new files were copied into `content/` unchanged and are byte-identical to the originals. The old ones are in `backups/*.before-v3.md`.
- **The new files do not contain the link fixes made after the learner's approval in version 2** (the three failed-link fixes and the 27 redirect updates, with the OWASP label change). They came from a different source. I did not apply them again because the brief says not to rewrite the content files. The new link check (`link_report.md`) says which of those addresses still fail; the list is in `LINK_PROPOSALS.md`.
- The parser keeps the shape of the spec's reference code (3.3): `deep_md`, `deep_sections` (title, markdown) and `deep_quiz` (question, answer) per card. A test runs the spec's own code on the same file and compares both results for every card. Startup fails with the card id and field when a card has no `#### Deep dive`, when the deep dive has no `#####` sections, or when a line in "Check yourself" is not `question → *answer*` (the reference code would drop such a line without a word, and its answer would never show).
- The short version never contains deep-dive text. The deep dive is cut off first, then the short version's fields are read from what is left.
- Reading time on the button is words divided by 120 (slow on purpose: it is study reading), at least 1 minute. It is worked out from the text, not typed in. The sketch's "about 5 min" was only a drawing; real deep dives come out at 2 to 5.
- The core-path heading in the new files says "...; 8 to 9 weeks with every core deep dive". The app already shows that heading from the file, so the path page now says it. Two tests that had the old wording typed in now read the wording from the file.

### Page layout (1.8)
- One shell for every page: top bar, 280 px sidebar, then a tinted page with a centred white panel (up to 1120 px). The bottom bar appears on card pages only. The window scrolls (not a box inside the page); the top bar and the sidebar stay in place, the sidebar with its own scrollbar.
- Text is 19 px, line height 1.7, 1 em between paragraphs, at most 820 px wide. Wide blocks (the lab, code, tables, the deep dive) may use up to 1040 px. This is done with one CSS rule on the children of the page and of the markdown text, so a table inside a text paragraph's container can still be wider than the text.
- The root size is set by `data-size` on `<html>` (a fixed list of pixel sizes: 15, 17, 19, 21, 23, 26) instead of an inline style, because the page's Content-Security-Policy forbids inline styles. All other sizes are in `rem`, so A- and A+ scale everything, widgets included. The step list is in `app/settings.py` and is the only copy (the script reads it from the page).
- Narrow screens (under 900 px): the sidebar is a drawer behind the menu button, with a dimmed background; Escape or a tap outside closes it, focus goes back to the button, and while it is closed its links cannot be reached with Tab. The top bar there keeps only menu, name, track switch and Settings. Search, text size and theme move into the drawer and Settings so the bar fits at 360 px.
- The sketch's `[Track: AI v]` is the existing two-option pill switch, kept. The breadcrumb shows the full course name ("AI Engineering / E-09").
- Colour: `--page` is the tinted background, `--bg` the panel. `tests/test_contrast.py` now also checks text, muted and the star colour on the page tint and every code colour on the code block.

### Sidebar
- Groups: by Part in both tracks. In the AI file every course is exactly one Part, so this is "by course" there (the sidebar shows "Part 2 / AI Engineering"), and for fraud it is the eight Part headings of the file. The name comes from the file: the course name when a course is one part, else the part's own name.
- Open groups: the one that holds the current card is always open. On other pages (home, path, glossary) the group of the last card you read opens, and on a course page of the AI track that course opens. The other groups open only if you opened them; that choice is saved (`state.sidebar_groups`, a list). Closing the current group is not saved, because it would hide the boxed current card. The whole sidebar open or closed is `state.sidebar`.
- The current card gets a box (`aria-current="page"`) and the sidebar is scrolled so it sits in the middle. The page links (Core path, Glossary, Projects, Review with its due count) stay pinned at the top of the sidebar while the cards scroll. Review is in the sidebar because the old top menu that held it is gone; the spec lists only three links, this is a fourth. There is no "Home" link: the app name is it.
- Status dot: ring is new, half filled is read, ring with a dot is to review, filled is known. The shape, not only the colour, tells them apart, and a hidden word is added for screen readers. "Done" in a group's count means known.

### Bottom bar and card page
- The bottom bar is: course name, previous arrow, "group n/total", next arrow, Done, Next. Previous and Next follow the order you came in by (core path, review, or course), as before. "Group n/total" counts inside the Part for the course order (so "Fraud types and schemes 6/10"), inside the week on the core path, and inside the due list in review. The top line of the card says the same and names the Part when it is not the course.
- The next arrow and the Next button go to the same place (the sketch has both). On a phone the arrow, the course name and the group name are dropped so Previous, the count, Done and Next fit.
- Done is the same as Got it: it saves `known`, and both buttons show their pressed state. It cannot be undone from the bar, like Got it. It can be used without opening the answer, as the sketch has it.
- The old Previous / Next buttons inside the card were removed (they are in the bottom bar now). The panel has enough bottom padding that the fixed bar never covers the last line.
- The lab opens in a panel under the explanation, up to 1040 px wide and at least 16:9 on a desktop (it grows if its content is taller). Pictures inside are capped at 70% of the window height.

### Deep dive (1.9)
- A `<details>` element, so it works with the keyboard and without any script. Closed on every load unless "Always open deep dives" (Settings, `state.deep_open`) is on. `d` toggles it and scrolls to its button. A link to a place inside it (`/card/E-09#deep-common-mistakes`, or `#deep-dive` from search) opens it.
- Chips are built from the sections the card has, in file order. The deep dive's "Check yourself" is drawn from the parsed questions only, so the numbered answer list is never in the page. Each answer is its own `<details>` with a "Show answer" button and does not post anything: only Got it, Review again and Done change the status. Test: answers stay hidden, the status stays `new`.
- Code: one rule for all code fences in the app (so the short version's code, such as I-07, gets the same box). Each block has the language name, a Copy button and a focusable region; it never wraps and scrolls inside its box; arrow keys scroll it instead of changing card. Copy writes the exact text of the file (tested against the file for six cards across both tracks; Edge on Windows hands clipboard text back with CRLF line ends, so the test compares after turning CRLF into LF. The copy itself was not checked byte for byte on the clipboard). If the browser refuses the clipboard, the code is selected and the button says "Press Ctrl+C". The app never runs the code.
- Colouring: highlight.js 11.11.1 (BSD-3, ES-module build, fetched from the npm package `@highlightjs/cdn-assets` through jsDelivr once, now copied into `app/static/vendor/highlightjs/` with its licence). Only core, Python and bash were copied, because the files contain only those two languages (166 and 2 blocks). Pages with no code do not load it. The colours are my own set of CSS variables, checked for contrast in both themes, not a vendored theme. I did not compare the copied files against an upstream checksum.
- "Read for this card" is small text, its links open in a new tab, and "Written from general knowledge." shows exactly as written.

### Glossary and search over the deep dive
- The deep dive is a second layer: each term is underlined at its first use in the short version and again at its first use in the deep dive (so at most twice per card). "Stop underlining this" and the header switch apply to both layers. Nothing is underlined in code, links or headings. The popover data lists the terms of both layers.
- Search has one extra row per card for the deep dive (`kind = 'deep'`). A card matched in both is listed once, by its better hit; a deep-dive hit says "in the deep dive" and links to `#deep-dive`, which opens it. Code words (such as `allclose`) are searchable. The search table is rebuilt at every start, as before.

### Keys and top bar
- `/` now moves focus to the search box in the top bar (it used to open the search page). On a phone, where the box is hidden, it opens the search page. `b` hides or shows the sidebar (or the drawer). Arrow keys and `d` are ignored while typing in a box; arrows are also ignored inside a focused code block, a table or a widget.
- The theme button in the top bar switches light and dark and shows the one you will get ("Dark mode"). "Match my device" stays in Settings. Text size and the always-open setting are also saved in `state` (`font_size`, `deep_open`).

### Tests
- Existing tests were changed only where the page structure or the content wording changed (class names, the heading note, `/` behaviour, `Show answer` now existing once per quiz question, the sidebar repeating each card row so row locators are scoped to `main`, and the keyboard-walk test now uses the skip link first because the sidebar comes before the text). A helper (`tests/card_html.py`) lists every HTML piece of a card, short version and deep dive.

- The code formatter (ruff 0.17) also formats Python examples inside Markdown files, which silently rewrote the content copies during this work. It is now told to skip `*.md`, `content/` and `backups/` (`pyproject.toml`). The two files in `content/` were put back byte for byte from the originals before the final test run (508 passed) and the final screenshots.
