# Progress

Spec: `../webapp_build_spec.md` (version 3: two tracks, deep dives, new page layout). Content: `content/learning_content.md` (AI) and `content/fraud_content.md` (fraud); do not edit them.
Decisions: `DECISIONS.md`. Problems found in the content files: `CONTENT_ISSUES.md`.

Run the app: double-click `start.bat` (or `.venv\Scripts\flask.exe --app app run`), then open http://127.0.0.1:5000
Run tests: `.venv\Scripts\python.exe -X utf8 -m pytest -q` (several minutes, includes real-browser tests in Edge)
Lint: `.venv\Scripts\ruff.exe check .`
Back-ups of the learner's database (before v2 and before v3) and the earlier content files: `backups/` (not in git).

## Version 1 (AI track): done
Milestones 1 to 7 are done and committed (last v1 commit `95e8b93`): parser, pages, hover glossary, progress and review, search, projects and notes, 12 AI widgets, focus mode, readable font, contrast and no-external-request tests, link checker, README.

## Version 2 (fraud track): done
1. `content/fraud_content.md` and the track idea (`app/tracks.py`, `TRACKS`, header switch, `GET /track/<key>`).
2. Parser handles the F prefix; core path found by its `Week` header; projects and glossary found by heading text.
3. One glossary per track (`ai:` and `fraud:` term ids).
4. `track` state, `last_card:<track>`, search table with a `track` column; a v1 database is migrated on start.
5. The six fraud widgets (F-10, F-20, F-23, F-24, F-25, F-30), each checked against its spec 5.4 value.
6. Tests extended (369 pass). Link check run on both files; the learner approved the replacements and they were applied (see `LINK_PROPOSALS.md`). Re-check: 201 of 211 ok, 5 failures look like network problems.

## Version 3 (deep dives, new layout): done, see the results line at the end of this section
1. Parser (spec 3.3): deep dive, sections and quiz per card; counts checked (113 and 52 cards, 339 and 156 quiz questions, every card has a deep dive); a test compares our parser with the spec's own code. Committed as step 1.
2. Page shell (1.8): top bar, 280 px sidebar, wide panel, 19 px text, bottom bar; sidebar drawer under 900 px; text size A- and A+; theme button; focus mode keeps the bottom bar.
3. Deep dive (1.9): closed by default, `d`, chips, quiz with hidden answers, highlighted code with Copy, reading list, "always open" setting.
4. Glossary underlines (second layer in the deep dive) and search (deep dive rows) extended.
5. Tests extended: `test_deep_dive_and_shell.py`, `test_browser_layout.py`, `test_browser_deep_dive.py`; older tests updated where the page or the content wording changed.
6. Docs: README, DECISIONS, this file.
7. Results (16 December 2026): the full suite, browser tests included, gave 508 passed, 0 failed, 0 skipped (about 14 minutes, Edge only). Layout measured at 1920x1080, 1280x800 and 360 px wide in light and dark on 16 pages: no sideways scrolling. Screenshots are in `screenshots/v3/` (not in git). Link check on the new content: 290 links, 249 ok, 29 redirected, 4 blocked by the web filter, 8 failed; nothing changed (see `LINK_PROPOSALS.md`).

## Next
- Waiting for the learner: feedback on the new layout, reading comfort and the hover help; the link fixes from version 2 are not in the new content files (see `DECISIONS.md` and `LINK_PROPOSALS.md`).
- Optional (P2, not started): progress export/import, Dockerfile, the widget families of spec 5.3 for the other cards.

## Known problems
- "‖" is an alias of "‖x‖": in "‖a‖" only the first bar is underlined.
- A term cannot match across two text nodes ("KV **cache**" with only "cache" in bold).
- Not built: P2 items (progress export/import, Dockerfile, the widget families of spec 5.3). The 12 AI widgets exist; the other cards show their "Lab idea" text.
- Tested in Edge only; no screen reader; the network was never literally switched off (the test is "no request leaves the app").
