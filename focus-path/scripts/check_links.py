"""Check every free-source link in both content files. Run by hand, never at app start.

    .venv\\Scripts\\python.exe -X utf8 scripts/check_links.py

Sends HEAD, then GET if HEAD is refused. 15 second timeout, a pause between requests.
Writes link_report.md next to this project's README. It only reports: it never changes a link.
"""

import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.content import TRACKS, Content, parse_sources  # noqa: E402

CONTENT_DIR = PROJECT_ROOT / "content"
REPORT_PATH = PROJECT_ROOT / "link_report.md"
TIMEOUT_SECONDS = 15
PAUSE_SECONDS = 0.5
USER_AGENT = "Mozilla/5.0 (compatible; link-check; polite, one request at a time)"


def appendix_b_status(text):
    """URL -> the Status column of Appendix B (check, seen, repository confirmed)."""
    section = text.split("# Appendix B", 1)[1]
    statuses = {}
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[1].startswith("http"):
            statuses[cells[1]] = cells[2]
    return statuses


def collect_links(links, content, text):
    """Add to links: URL -> {"title", "cards", "status"}, from the card sources, the deep dive
    reading lists, the links in the project part (such as the fraud datasets table) and
    Appendix B."""
    for card in content.cards:
        for title, url in card["sources"]:
            entry = links.setdefault(url, {"title": title, "cards": [], "status": ""})
            entry["cards"].append(card["id"])
        reading_list = dict(card["deep_sections"]).get("Read for this card", "")
        for title, url in parse_sources(reading_list):
            entry = links.setdefault(url, {"title": title, "cards": [], "status": ""})
            entry["cards"].append(f"{card['id']} (deep dive)")
    for section in content.project_sections:
        for title, url in re.findall(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", section["body_md"]):
            entry = links.setdefault(url, {"title": title, "cards": [], "status": ""})
            entry["cards"].append(f"{section['title']} (projects)")
    for url, status in appendix_b_status(text).items():
        links.setdefault(url, {"title": "(Appendix B only)", "cards": [], "status": ""})[
            "status"
        ] = status
    return links


def ask(url, method):
    request = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return response.status, response.geturl()


def check(url):
    """Return ("ok" | "redirected" | "blocked" | "failed", detail)."""
    last_problem = ""
    for method in ("HEAD", "GET"):
        try:
            status, final_url = ask(url, method)
        except urllib.error.HTTPError as problem:
            last_problem = f"{method} gave HTTP {problem.code}"
            continue
        except (urllib.error.URLError, TimeoutError, OSError) as problem:
            last_problem = f"{method} failed: {getattr(problem, 'reason', problem)}"
            continue
        if "zscaler" in final_url.lower():
            return "blocked", "sent to a web-filter notice page, so the real site was not checked"
        same = final_url.rstrip("/") == url.rstrip("/")
        return (
            ("ok", f"HTTP {status}") if same else ("redirected", f"HTTP {status}, now {final_url}")
        )
    return "failed", last_problem


def main():
    links = {}
    for track_key, track in TRACKS.items():
        text = (CONTENT_DIR / track["file"]).read_text(encoding="utf-8")
        collect_links(links, Content(text, track_key), text)
    results = {"ok": [], "redirected": [], "blocked": [], "failed": []}
    for number, (url, info) in enumerate(sorted(links.items()), start=1):
        outcome, detail = check(url)
        results[outcome].append((url, info, detail))
        print(f"[{number}/{len(links)}] {outcome:10} {url}", flush=True)
        time.sleep(PAUSE_SECONDS)

    lines = [
        "# Link report",
        "",
        f"{len(links)} unique links: {len(results['ok'])} ok, "
        f"{len(results['redirected'])} redirected, "
        f"{len(results['blocked'])} blocked by a web filter "
        f"(not checked), {len(results['failed'])} failed.",
        "",
        "Nothing was changed. Replacements are for you to approve.",
        "",
    ]
    for outcome in ("failed", "blocked", "redirected", "ok"):
        lines += [f"## {outcome.capitalize()} ({len(results[outcome])})", ""]
        for url, info, detail in results[outcome]:
            cards = ", ".join(sorted(set(info["cards"]))) or "none"
            lines.append(f"- {url} ({info['status'] or 'no status'}; cards: {cards}) - {detail}")
        lines.append("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
