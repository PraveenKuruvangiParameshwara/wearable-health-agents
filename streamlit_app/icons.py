"""A small hand-authored, SF Symbols–inspired line-icon set (original
geometry, not traced from Apple's proprietary glyphs) — used in place of
emoji for metric cards, badges, and chat avatars so iconography reads as
one consistent, monochrome vector system rather than mixed platform emoji.

Every icon: 24x24 viewBox, 1.7px round-cap/round-join stroke, no fill,
`currentColor` so it tints with whatever color the caller wraps it in.
"""
from __future__ import annotations

_STROKE = 'fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"'

ICONS: dict[str, str] = {
    "heart": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M12 20.2 4.6 13c-2-2-2-5.2 0-7.1 2-2 5.1-2 7 .3.4.4.7.9.9 1.3.2-.4.5-.9.9-1.3 1.9-2.3 5-2.3 7-.3 2 1.9 2 5.1 0 7.1L12 20.2Z"/></svg>',
    "moon": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M19.5 14.6A8.5 8.5 0 1 1 9.4 4.5a7 7 0 0 0 10.1 10.1Z"/></svg>',
    "bolt": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M13 3 5 13.5h5.5L10 21l8-10.5h-5.5L13 3Z" stroke-linejoin="round"/></svg>',
    "footprints": f'<svg viewBox="0 0 24 24" {_STROKE}><ellipse cx="8" cy="7.5" rx="2.6" ry="3.6" transform="rotate(-18 8 7.5)"/><path d="M6 13.5c0 2.3 1 3.2 1 5.3 0 1.2-.9 2.2-2 2.2S3 20 3 18.8"/><ellipse cx="16.4" cy="12.5" rx="2.6" ry="3.6" transform="rotate(14 16.4 12.5)"/><path d="M14.6 18.3c0 2.3 1 3.2 1 5.3"/></svg>',
    "waveform": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M2 12h3l1.5-6 3 14L12 4l2.5 16L16 12h6"/></svg>',
    "stethoscope": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M5 3v6a4 4 0 0 0 8 0V3"/><path d="M13 9v3a5 5 0 0 0 10 0v-1"/><circle cx="20.5" cy="9.5" r="1.4"/><circle cx="9" cy="18.5" r="2.5"/></svg>',
    "robot": f'<svg viewBox="0 0 24 24" {_STROKE}><rect x="4" y="9" width="16" height="11" rx="3"/><path d="M12 9V5"/><circle cx="12" cy="3.3" r="1.3"/><circle cx="9" cy="14.5" r="1.1" fill="currentColor" stroke="none"/><circle cx="15" cy="14.5" r="1.1" fill="currentColor" stroke="none"/><path d="M8 20v1.5M16 20v1.5"/></svg>',
    "search": f'<svg viewBox="0 0 24 24" {_STROKE}><circle cx="10.5" cy="10.5" r="6.5"/><path d="m20 20-4.3-4.3"/></svg>',
    "graph": f'<svg viewBox="0 0 24 24" {_STROKE}><circle cx="5" cy="6" r="2"/><circle cx="19" cy="6" r="2"/><circle cx="12" cy="13" r="2"/><circle cx="6" cy="20" r="2"/><circle cx="18" cy="19" r="2"/><path d="M6.7 7.3 10.6 11.8M17.3 7.3 13.4 11.8M11 14.8 7 18.3M13.4 14.5l3.7 3.5"/></svg>',
    "gear": f'<svg viewBox="0 0 24 24" {_STROKE}><circle cx="12" cy="12" r="3.2"/><path d="M12 3.5v2.4M12 18.1v2.4M20.5 12h-2.4M5.9 12H3.5M18 6l-1.7 1.7M7.7 16.3 6 18M18 18l-1.7-1.7M7.7 7.7 6 6"/></svg>',
    "shield_check": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M12 3 4.5 5.8v5.4C4.5 16 7.7 19.7 12 21c4.3-1.3 7.5-5 7.5-9.8V5.8L12 3Z"/><path d="m9 12 2.2 2.2L15.5 10"/></svg>',
    "box": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M12 3 4 7v10l8 4 8-4V7l-8-4Z"/><path d="M4 7 12 11l8-4M12 11v10"/></svg>',
    "triangle_alert": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M12 4 2.5 20h19L12 4Z" stroke-linejoin="round"/><path d="M12 10v4.5"/><circle cx="12" cy="17.6" r="0.9" fill="currentColor" stroke="none"/></svg>',
    "layers": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="m12 3 9 5-9 5-9-5 9-5Z" stroke-linejoin="round"/><path d="m3 13 9 5 9-5"/></svg>',
    "watch": f'<svg viewBox="0 0 24 24" {_STROKE}><rect x="7" y="7" width="10" height="12" rx="3.5"/><path d="M9.5 7V4.3h5V7M9.5 19v2.7h5V19M17 10.5h1.5M17 13.5h1"/></svg>',
    "send": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M3.5 12 20.5 4l-4 16-5-6-6-2Z" stroke-linejoin="round"/></svg>',
    "sparkles": f'<svg viewBox="0 0 24 24" {_STROKE}><path d="M12 3v3.4M12 17.6V21M3 12h3.4M17.6 12H21M6.2 6.2l2 2M15.8 15.8l2 2M17.8 6.2l-2 2M8.2 15.8l-2 2" /><circle cx="12" cy="12" r="2.6"/></svg>',
}


def icon(name: str, size: int = 16) -> str:
    svg = ICONS.get(name, ICONS["sparkles"])
    return svg.replace("<svg ", f'<svg width="{size}" height="{size}" ', 1)


def flatten_html(text: str) -> str:
    """Collapses a multi-line HTML/CSS/SVG template to one line.

    Markdown renders a 4+-space-indented line as a literal code block,
    and a blank line inside an HTML block ends raw-HTML parsing early —
    both trivially triggered by writing multi-line f-string templates at
    Python's own source indentation. Stripping every line and joining
    with a single space sidesteps both rules entirely.
    """
    return " ".join(line.strip() for line in text.strip().split("\n") if line.strip())
