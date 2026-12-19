"""Apple Human Interface Guidelines–style theme for the dashboard: the
system font stack (San Francisco on macOS, graceful fallback elsewhere),
Apple's documented semantic system colors (light + dark), the HIG type
ramp, an 8pt spacing grid, and a small set of HTML components (metric
card, section header, status badge) rendered with the hand-authored
line-icon set in `icons.py` instead of emoji.
"""
from __future__ import annotations

import streamlit as st

from streamlit_app.icons import flatten_html
from streamlit_app.icons import icon as render_icon

# Apple's published iOS/macOS semantic system colors (light / dark pairs).
COLORS = {
    "blue":   {"light": "#0066CC", "dark": "#0A84FF"},
    "red":    {"light": "#FF3B30", "dark": "#FF453A"},
    "green":  {"light": "#2FA84F", "dark": "#32D74B"},
    "orange": {"light": "#FF9500", "dark": "#FF9F0A"},
    "indigo": {"light": "#5856D6", "dark": "#5E5CE6"},
    "teal":   {"light": "#30B0C7", "dark": "#40C8E0"},
    "pink":   {"light": "#FF2D55", "dark": "#FF375F"},
    "purple": {"light": "#AF52DE", "dark": "#BF5AF2"},
    "gray":   {"light": "#8E8E93", "dark": "#98989D"},
}

FONT_STACK = '-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Helvetica Neue", Arial, sans-serif'
MONO_STACK = '"SF Mono", "SFMono-Regular", Menlo, Consolas, monospace'


def inject_global_css() -> None:
    st.markdown(
        flatten_html(f"""
        <style>
        :root {{
            --awhp-bg: #F5F5F7;
            --awhp-surface: #FFFFFF;
            --awhp-surface-2: #F5F5F7;
            --awhp-label: #1D1D1F;
            --awhp-label-2: #6E6E73;
            --awhp-separator: rgba(0,0,0,0.08);
            --awhp-blue: {COLORS['blue']['light']};
            --awhp-radius-sm: 8px;
            --awhp-radius-md: 14px;
            --awhp-radius-lg: 20px;
        }}
        @media (prefers-color-scheme: dark) {{
            :root {{
                --awhp-bg: #000000;
                --awhp-surface: #1C1C1E;
                --awhp-surface-2: #000000;
                --awhp-label: #F5F5F7;
                --awhp-label-2: #98989D;
                --awhp-separator: rgba(255,255,255,0.12);
                --awhp-blue: {COLORS['blue']['dark']};
            }}
        }}

        html, body, [class*="css"] {{ font-family: {FONT_STACK} !important; }}
        .stApp {{ background: var(--awhp-bg); }}
        [data-testid="stMainBlockContainer"] {{ padding-top: 2.6rem; padding-bottom: 3rem; max-width: 1180px; }}
        [data-testid="stVerticalBlock"] {{ gap: 0.6rem; }}

        /* ---- Apple HIG type ramp ---- */
        h1, h2, h3, h4 {{ font-family: {FONT_STACK} !important; color: var(--awhp-label); }}
        h1 {{ font-weight: 700 !important; font-size: 2.25rem !important; letter-spacing: -0.021em !important; line-height: 1.07 !important; }}
        h2 {{ font-weight: 700 !important; font-size: 1.375rem !important; letter-spacing: -0.012em !important; line-height: 1.2 !important; }}
        h3 {{ font-weight: 600 !important; font-size: 1.0625rem !important; letter-spacing: -0.003em !important; line-height: 1.3 !important; }}
        p, li, span {{ letter-spacing: -0.003em; }}
        [data-testid="stCaptionContainer"] {{ color: var(--awhp-label-2) !important; font-size: 0.8125rem !important; }}
        [data-testid="stMarkdownContainer"] p {{ color: var(--awhp-label); font-size: 0.94rem; line-height: 1.5; }}

        /* ---- sidebar: Settings-app grouped panel ---- */
        [data-testid="stSidebar"] {{
            background: var(--awhp-surface);
            border-right: 1px solid var(--awhp-separator);
        }}
        [data-testid="stSidebar"] [data-testid="stMainBlockContainer"] {{ padding-top: 2rem; }}
        [data-testid="stSidebar"] hr {{ border-color: var(--awhp-separator); margin: 14px 0; }}

        /* ---- tabs: segmented control, 8pt grid ---- */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 2px;
            background: var(--awhp-surface-2);
            border: 1px solid var(--awhp-separator);
            padding: 4px;
            border-radius: var(--awhp-radius-sm);
        }}
        .stTabs [data-baseweb="tab"] {{
            height: 34px;
            border-radius: 7px !important;
            color: var(--awhp-label-2);
            font-weight: 510;
            font-size: 0.84rem;
            background: transparent;
            transition: background 0.15s ease, color 0.15s ease;
        }}
        .stTabs [data-baseweb="tab"]:hover {{ color: var(--awhp-label); }}
        .stTabs [data-baseweb="tab"][aria-selected="true"] {{
            background: var(--awhp-surface);
            color: var(--awhp-label);
            box-shadow: 0 1px 3px rgba(0,0,0,0.1), 0 1px 1px rgba(0,0,0,0.04);
        }}
        .stTabs [data-baseweb="tab-highlight"] {{ display: none; }}
        .stTabs [data-baseweb="tab-border"] {{ display: none; }}

        /* ---- buttons: rounded, systemBlue filled, tactile ---- */
        .stButton > button {{
            border-radius: var(--awhp-radius-sm);
            font-weight: 590;
            font-size: 0.86rem;
            border: 1px solid var(--awhp-separator);
            transition: transform 0.06s ease, box-shadow 0.15s ease;
        }}
        .stButton > button:hover {{ box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
        .stButton > button:active {{ transform: scale(0.97); }}
        .stButton > button:focus-visible {{ outline: 2px solid var(--awhp-blue); outline-offset: 1px; }}
        .stButton > button[kind="primary"] {{ background: var(--awhp-blue); border-color: var(--awhp-blue); }}

        /* ---- default st.metric, where still used ---- */
        [data-testid="stMetric"] {{
            background: var(--awhp-surface);
            border: 1px solid var(--awhp-separator);
            border-radius: var(--awhp-radius-md);
            padding: 16px 18px 14px;
        }}
        [data-testid="stMetricLabel"] {{ color: var(--awhp-label-2); font-size: 0.78rem; font-weight: 510; }}
        [data-testid="stMetricValue"] {{ color: var(--awhp-label); font-weight: 700; font-variant-numeric: tabular-nums; }}

        /* ---- alerts / expanders / tables / chat: rounder, quieter ---- */
        [data-testid="stAlert"] {{ border-radius: var(--awhp-radius-md); border: 1px solid var(--awhp-separator); }}
        [data-testid="stExpander"] {{ border-radius: var(--awhp-radius-md); border: 1px solid var(--awhp-separator); overflow: hidden; }}
        [data-testid="stDataFrame"] {{ border-radius: var(--awhp-radius-md); overflow: hidden; border: 1px solid var(--awhp-separator); }}
        [data-testid="stChatMessage"] {{ background: var(--awhp-surface); border: 1px solid var(--awhp-separator); border-radius: var(--awhp-radius-md); padding: 4px 6px; }}
        [data-testid="stChatInput"] textarea {{ border-radius: var(--awhp-radius-md) !important; }}

        /* ---- AWHP custom components ---- */
        .awhp-eyebrow {{
            font-family: {MONO_STACK};
            font-size: 0.72rem; font-weight: 600; letter-spacing: 0.09em;
            text-transform: uppercase; color: var(--awhp-blue); margin-bottom: 6px;
        }}
        .awhp-card-row {{ display: flex; gap: 10px; flex-wrap: wrap; margin: 6px 0 20px; }}
        .awhp-card {{
            flex: 1 1 150px;
            background: var(--awhp-surface);
            border: 1px solid var(--awhp-separator);
            border-radius: var(--awhp-radius-md);
            padding: 16px 18px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.03);
            transition: box-shadow 0.15s ease, transform 0.15s ease;
        }}
        .awhp-card:hover {{ box-shadow: 0 4px 14px rgba(0,0,0,0.07); transform: translateY(-1px); }}
        .awhp-card-icon {{
            width: 32px; height: 32px; border-radius: 9px;
            display: flex; align-items: center; justify-content: center;
            margin-bottom: 12px;
            background: color-mix(in srgb, var(--tone) 15%, transparent);
            color: var(--tone);
        }}
        .awhp-card-value {{
            font-size: 1.5rem; font-weight: 700; color: var(--awhp-label);
            font-variant-numeric: tabular-nums; line-height: 1.1; letter-spacing: -0.015em;
        }}
        .awhp-card-label {{ font-size: 0.78rem; color: var(--awhp-label-2); margin-top: 3px; font-weight: 500; }}
        .awhp-card-sub {{ font-size: 0.72rem; color: var(--tone); margin-top: 8px; font-weight: 600; }}

        .awhp-badge {{
            display: inline-flex; align-items: center; gap: 6px;
            padding: 5px 12px; border-radius: 999px;
            font-size: 0.78rem; font-weight: 600;
            background: color-mix(in srgb, var(--tone) 14%, transparent);
            color: var(--tone);
        }}
        .awhp-badge svg {{ width: 13px; height: 13px; }}

        .awhp-chat-icon {{
            width: 28px; height: 28px; border-radius: 50%;
            display: flex; align-items: center; justify-content: center;
            background: color-mix(in srgb, var(--tone) 16%, transparent);
            color: var(--tone); flex-shrink: 0;
        }}
        </style>
        """),
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str | None = None, eyebrow: str | None = None) -> None:
    if eyebrow:
        st.markdown(f'<div class="awhp-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.markdown(f"### {title}")
    if subtitle:
        st.caption(subtitle)


def metric_card(icon: str, value: str, label: str, tone: str = "blue", sub: str | None = None) -> str:
    hex_tone = COLORS.get(tone, COLORS["blue"])["light"]
    sub_html = f'<div class="awhp-card-sub">{sub}</div>' if sub else ""
    # No leading whitespace on any line: Markdown treats 4+ leading spaces
    # as a literal code block, which would print this HTML as text instead
    # of rendering it.
    return (
        f'<div class="awhp-card" style="--tone:{hex_tone}">'
        f'<div class="awhp-card-icon">{render_icon(icon, 16)}</div>'
        f'<div class="awhp-card-value">{value}</div>'
        f'<div class="awhp-card-label">{label}</div>'
        f"{sub_html}"
        f"</div>"
    )


def metric_row(cards: list[dict]) -> None:
    html = '<div class="awhp-card-row">' + "".join(
        metric_card(c["icon"], c["value"], c["label"], c.get("tone", "blue"), c.get("sub")) for c in cards
    ) + "</div>"
    st.markdown(html, unsafe_allow_html=True)


def badge(text: str, tone: str = "blue", icon: str | None = None) -> str:
    hex_tone = COLORS.get(tone, COLORS["blue"])["light"]
    icon_html = render_icon(icon, 13) if icon else ""
    return f'<span class="awhp-badge" style="--tone:{hex_tone}">{icon_html}{text}</span>'


def chat_icon_html(icon: str, tone: str = "blue") -> str:
    hex_tone = COLORS.get(tone, COLORS["blue"])["light"]
    return f'<div class="awhp-chat-icon" style="--tone:{hex_tone}">{render_icon(icon, 15)}</div>'
