"""Text and button colours must be readable in both themes (WCAG AA: 4.5 to 1)."""

import re
from pathlib import Path

import pytest

CSS = (Path(__file__).parent.parent / "app" / "static" / "css" / "app.css").read_text(
    encoding="utf-8"
)


def theme_colours(theme):
    """All --name: #hex pairs from the blocks for one theme (not the auto-dark media query)."""
    found = {}
    for head, body in re.findall(r"([^{}]+)\{([^{}]*)\}", CSS):
        if head.strip().endswith(f':root[data-theme="{theme}"]'):
            found.update(re.findall(r"--([\w-]+):\s*(#[0-9a-fA-F]{6})", body))
    return found


def luminance(hex_colour):
    channels = [int(hex_colour[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(first, second):
    lighter, darker = sorted((luminance(first), luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


PAIRS = [
    ("text", "bg"),
    ("text", "surface"),
    ("muted", "bg"),
    ("muted", "surface"),
    ("accent", "bg"),
    ("accent", "surface"),
    ("accent-text", "accent"),
    ("math", "bg"),
    ("math", "surface"),
    ("forward", "bg"),
    ("forward", "surface"),
    ("backward", "bg"),
    ("backward", "surface"),
    ("good", "bg"),
    ("good", "surface"),
    # version 3: the sidebar sits on the tinted page, code is coloured on the surface
    ("text", "page"),
    ("muted", "page"),
    ("math", "page"),
    ("code-keyword", "surface"),
    ("code-string", "surface"),
    ("code-comment", "surface"),
    ("code-number", "surface"),
    ("code-builtin", "surface"),
    ("code-title", "surface"),
]


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize(("foreground", "background"), PAIRS)
def test_colour_pairs_are_readable(theme, foreground, background):
    colours = theme_colours(theme)
    ratio = contrast(colours[foreground], colours[background])
    assert ratio >= 4.5, f"{theme}: {foreground} on {background} is {ratio:.2f}"
