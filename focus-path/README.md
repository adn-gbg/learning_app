# Focus Path

A small local web app for learning, one card at a time. It has two tracks: **AI** (engineering, research and operations) and **Fraud** (fraud management and detection in consumer banking).
It runs on your computer only. Your progress and notes are saved in one file, `progress.db`.
All text comes from two files in `content/`: `learning_content.md` (AI) and `fraud_content.md` (fraud).

## Run it

**Windows:** double-click `start.bat`. The first run builds the Python environment (about a minute), then opens http://127.0.0.1:5000.

**Linux, macOS or WSL2** (Python 3.11 or newer), three commands:

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/flask --app app run
# then open http://127.0.0.1:5000
```

Stop it with Ctrl+C in the window where it runs.

## Using it

- **The page:** a top bar (menu, track switch, where you are, search, text size, theme, settings), a **sidebar** on the left with the page links and every card of the track grouped by course or part, a wide reading panel, and on card pages a bottom bar with Previous, Next and Done. On a narrow screen (under 900 px) the sidebar is a drawer behind the menu button.
- **Sidebar:** only the group you are in is open. Open others with a click; the app remembers which. Each group shows done out of total, each card a status dot (ring = new, half = read, ring with dot = to review, filled = known) and a star for core cards. `b` or the menu button hides the whole sidebar and remembers it.
- **Track switch:** the AI / Fraud buttons in the header. Home, path, glossary, projects, search and review follow the track you are in. Each track remembers its own last card, so switching never loses your place.
- **Home** has one button: Start or Continue. Continue opens the exact card you left in this track.
- **Card:** read the short version (about 4 minutes), open "Show answer" when you are ready, then press Got it or Review again. Review again brings the card back after 1, 3, 7, then 21 days (the Review link in the sidebar lists what is due). The **Done** button in the bottom bar is the same as Got it.
- **Deep dive:** under every card, closed until you press "Open deep dive" (or `d`). It has chips that jump to How it works, Worked example, In code, When to use it, Common mistakes, Check yourself and Read for this card. Python code has a Copy button and is never run. Each "Check yourself" question has its own hidden answer, and these do not change the card's status. Search finds words in the deep dive too. Settings has "Always open deep dives".
- **Text size:** A- and A+ in the top bar (in Settings on a phone). The default is 19 px.
- **Underlined words** show a short explanation when you hover, focus or tap them. Each word is underlined once in the short version and once again in the deep dive. Turn this off in Settings, or press "Stop underlining this" on one word.
- **Try it** on 18 cards (12 AI, 6 fraud) opens a large interactive panel under the explanation. It loads only when you press the button. Other cards show a "Lab idea" description instead.
- **Keys:** left and right arrows move between cards (inside a focused code block they scroll it instead), `space` shows the answer, `g` and `r` rate it, `d` opens or closes the deep dive, `b` the sidebar, `/` jumps to search, `f` toggles focus mode (hides the top bar and sidebar, leaves the card and the bottom bar; an optional 25 minute timer counts down, with no sound). Keys are ignored while you type in a box.
- **Settings:** theme (match device, light, dark), an easier-to-read font (Atkinson Hyperlegible, included, licence in `app/static/vendor/atkinson/`), focus mode, always-open deep dives, and the underlines.

## Change the content

Edit `content/learning_content.md` or `content/fraud_content.md` and restart the app. At start it checks the file (card ids, links between cards, the core path, and that every card has a deep dive whose "Check yourself" lines read `question → *answer*`) and refuses to start with a message naming the card and field if something is wrong. Problems found in the original file are listed in `CONTENT_ISSUES.md`.

## Back up your progress

Close the app, then copy `progress.db` somewhere safe. To restore, put the file back in this folder. Deleting it starts you from the beginning. It is not part of git.

## Tests and checks

```
.venv\Scripts\python.exe -X utf8 -m pytest -q      # about 3 minutes; includes real-browser tests
.venv\Scripts\ruff.exe check .
.venv\Scripts\python.exe -X utf8 scripts/check_links.py   # checks every source link, writes link_report.md
```

The browser tests need Edge or Chrome (or `playwright install chromium`). The link checker is run by hand and only reports; it never edits a link.

## Known limits

- Opening a card of the other track (for example the E-08 link in a fraud project) moves you to that track.
- Single learner, single computer. No login, no sync. Bind address is 127.0.0.1 only.
- The hover glossary matches words inside one piece of text. A term split across bold and plain text is not underlined, and in "‖a‖" only the first bar is.
- Widgets use made-up numbers where they say so ("Illustration, not a measurement"). Cards other than the 18 listed in `app/widgets.py` show a "Lab idea" description, not a widget.
- Tested in Edge only. Not tested with a screen reader.
- Code colouring uses highlight.js 11.11.1 (BSD licence, only the Python and bash parts, in `app/static/vendor/highlightjs/`). Other languages would show as plain text.
- Decisions the spec left open are in `DECISIONS.md`. Current state and next steps are in `PROGRESS.md`.
