"""
PAAS Theme — Bloomberg Terminal Edition
========================================

Full Bloomberg-terminal visual system: pure-black background, amber/green/red
neon palette, monospaced everything, ticker tape, CRT scanlines, blinking
cursor, glitch FX. All legacy class names (`.glass-card`, `.quantum-divider`,
`.section-header`, `.sidebar-header`, `.beat-spy-badge`, `.metric-card`) are
preserved so existing pages keep working unchanged.
"""

# ── Bloomberg Terminal palette ────────────────────────────────────────────
COLORS = {
    # Brand-facing aliases (kept identical to the legacy names so any page that
    # imports COLORS["primary"] still works — values are remapped to terminal).
    "primary":        "#FFB000",   # Amber  — primary terminal accent
    "primary_light":  "#FFC940",   # Amber-light
    "secondary":      "#00E5FF",   # Cyan   — secondary accent
    "success":        "#00FF66",   # Neon green
    "danger":         "#FF3366",   # Neon red
    "warning":        "#FFB000",   # Amber
    "bg_dark":        "#000000",   # Pure black terminal background
    "bg_card":        "rgba(8, 8, 8, 0.92)",
    "bg_surface":     "rgba(20, 20, 20, 0.85)",
    "text":           "#E8E8E8",   # Off-white phosphor
    "text_secondary": "#7A7A7A",   # Dim gray label
    "border":         "rgba(255, 176, 0, 0.14)",
}

FONTS = {
    "main": "'JetBrains Mono', 'IBM Plex Mono', 'Courier New', monospace",
    "mono": "'JetBrains Mono', 'IBM Plex Mono', 'Courier New', monospace",
}


def get_custom_css() -> str:
    """Global Bloomberg-terminal CSS injected on every page."""
    return f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700;800&family=Share+Tech+Mono&family=IBM+Plex+Mono:wght@300;400;500;600;700&display=swap');

    :root {{
        --term-bg:        #000000;
        --term-bg-soft:   #0a0a0a;
        --term-panel:     rgba(10, 10, 10, 0.92);
        --term-panel-2:   rgba(18, 18, 18, 0.88);
        --amber:          #FFB000;
        --amber-soft:     #FFC940;
        --amber-dim:      rgba(255, 176, 0, 0.55);
        --green:          #00FF66;
        --green-dim:      rgba(0, 255, 102, 0.55);
        --red:            #FF3366;
        --red-dim:        rgba(255, 51, 102, 0.55);
        --cyan:           #00E5FF;
        --magenta:        #FF00AA;
        --text:           #E8E8E8;
        --text-dim:       #7A7A7A;
        --text-dimmer:    #4A4A4A;
        --grid-line:      rgba(255, 176, 0, 0.06);
        --border-amber:   rgba(255, 176, 0, 0.18);
        --border-dim:     rgba(255, 255, 255, 0.05);
        --radius-card:    2px;
        --radius-input:   2px;
        --radius-btn:     2px;
    }}

    /* ════════════════════════════════════════════════════════════════════
       GLOBAL BASE  •  pure black + animated phosphor grid + scanlines
    ════════════════════════════════════════════════════════════════════ */
    html, body, .stApp {{
        background: #000000 !important;
        color: var(--text);
        font-family: {FONTS["main"]};
    }}

    .stApp {{
        background:
            radial-gradient(ellipse 1200px 600px at 50% -10%, rgba(255,176,0,0.06) 0%, transparent 60%),
            radial-gradient(ellipse 800px 600px at 0% 100%, rgba(0,229,255,0.04) 0%, transparent 60%),
            radial-gradient(ellipse 800px 600px at 100% 100%, rgba(255,51,102,0.04) 0%, transparent 60%),
            linear-gradient(rgba(255, 176, 0, 0.025) 1px, transparent 1px) 0 0 / 100% 32px,
            linear-gradient(90deg, rgba(255, 176, 0, 0.025) 1px, transparent 1px) 0 0 / 32px 100%,
            #000000 !important;
        background-attachment: fixed !important;
        font-feature-settings: "ss01", "ss02", "calt" 0;
    }}

    /* CRT scanline overlay — fixed, animated, ignores pointer */
    .stApp::before {{
        content: '';
        position: fixed; inset: 0;
        background: repeating-linear-gradient(
            0deg,
            rgba(255,176,0,0.03) 0px,
            rgba(255,176,0,0.03) 1px,
            transparent 1px,
            transparent 3px
        );
        pointer-events: none;
        z-index: 999;
        mix-blend-mode: screen;
        animation: scanShift 8s linear infinite;
    }}

    /* Vignette */
    .stApp::after {{
        content: '';
        position: fixed; inset: 0;
        background: radial-gradient(ellipse at center, transparent 50%, rgba(0,0,0,0.55) 100%);
        pointer-events: none;
        z-index: 998;
    }}

    @keyframes scanShift {{
        0%   {{ background-position: 0 0; }}
        100% {{ background-position: 0 100px; }}
    }}

    /* ════════════════════════════════════════════════════════════════════
       TEXT  •  All Streamlit native text → terminal phosphor
    ════════════════════════════════════════════════════════════════════ */
    h1, h2, h3, h4, h5, h6,
    .stMarkdown p, .stMarkdown li, .stMarkdown span,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    label, .stRadio, .stCheckbox {{
        font-family: {FONTS["main"]} !important;
        color: var(--text) !important;
        letter-spacing: 0.3px;
    }}

    h1, h2, h3 {{
        text-transform: uppercase;
        letter-spacing: 1.5px !important;
        font-weight: 700 !important;
    }}

    /* Selection */
    ::selection {{ background: var(--amber); color: #000; }}

    /* Custom amber scrollbar */
    ::-webkit-scrollbar {{ width: 8px; height: 8px; }}
    ::-webkit-scrollbar-track {{ background: #050505; }}
    ::-webkit-scrollbar-thumb {{
        background: linear-gradient(180deg, #FFB000, #FF8800);
        border-radius: 0;
    }}
    ::-webkit-scrollbar-thumb:hover {{ background: var(--amber-soft); }}

    /* ════════════════════════════════════════════════════════════════════
       CARDS  •  terminal panels (sharp corners, amber rule, top tag)
    ════════════════════════════════════════════════════════════════════ */
    .glass-card,
    .metric-card {{
        position: relative;
        background: var(--term-panel);
        backdrop-filter: blur(6px);
        -webkit-backdrop-filter: blur(6px);
        border: 1px solid var(--border-amber);
        border-radius: 2px;
        padding: 22px;
        margin-bottom: 18px;
        transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.15s ease;
        overflow: hidden;
    }}
    .glass-card::before,
    .metric-card::before {{
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, var(--amber), var(--cyan), transparent);
        opacity: 0.6;
    }}
    .glass-card:hover,
    .metric-card:hover {{
        border-color: var(--amber);
        box-shadow: 0 0 0 1px rgba(255,176,0,0.25), 0 0 30px rgba(255,176,0,0.10);
        transform: translateY(-1px);
    }}

    /* ════════════════════════════════════════════════════════════════════
       SIDEBAR
    ════════════════════════════════════════════════════════════════════ */
    [data-testid="stSidebar"] {{
        background: #000000 !important;
        border-right: 1px solid var(--border-amber) !important;
        box-shadow: 4px 0 24px rgba(0,0,0,0.7);
    }}
    [data-testid="stSidebar"] > div {{ background: transparent !important; }}
    [data-testid="stSidebarNav"] {{ display: none !important; }}

    /* Sidebar inner amber rule */
    [data-testid="stSidebar"]::after {{
        content: '';
        position: absolute; top: 0; bottom: 0; right: 0; width: 1px;
        background: linear-gradient(180deg, transparent, var(--amber), transparent);
        opacity: 0.4;
        pointer-events: none;
    }}

    .sidebar-header {{
        font-family: {FONTS["mono"]};
        font-size: 1.05rem;
        font-weight: 800;
        color: var(--amber);
        margin-bottom: 0.2rem;
        letter-spacing: 3px;
        text-transform: uppercase;
        text-shadow: 0 0 12px rgba(255,176,0,0.45);
    }}

    [data-testid="stSidebarContent"] [data-testid="stPageLink-NavLink"] {{
        border: 1px solid transparent;
        border-radius: 0;
        padding: 6px 10px !important;
        margin-bottom: 2px;
        transition: all 0.15s ease;
        font-family: {FONTS["mono"]} !important;
        font-size: 0.82rem !important;
        text-transform: uppercase;
        letter-spacing: 1.2px;
    }}
    [data-testid="stSidebarContent"] [data-testid="stPageLink-NavLink"]:hover {{
        background: rgba(255,176,0,0.06) !important;
        border-color: var(--border-amber) !important;
        color: var(--amber) !important;
        transform: translateX(4px);
    }}
    [data-testid="stSidebarContent"] [data-testid="stPageLink-NavLink"] p {{
        color: var(--text) !important;
        font-family: {FONTS["mono"]} !important;
    }}
    [data-testid="stSidebarContent"] [data-testid="stPageLink-NavLink"]:hover p {{
        color: var(--amber) !important;
    }}

    /* ════════════════════════════════════════════════════════════════════
       METRICS  •  terminal stat blocks
    ════════════════════════════════════════════════════════════════════ */
    .stat-val {{
        font-family: {FONTS["mono"]};
        font-size: 2rem;
        font-weight: 700;
        line-height: 1;
        margin: 8px 0;
        color: var(--amber);
        text-shadow: 0 0 16px rgba(255,176,0,0.35);
    }}
    .stat-label {{
        color: var(--text-dim);
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 2.5px;
        font-weight: 600;
    }}

    .glow-text-primary   {{ color: var(--amber);  text-shadow: 0 0 10px rgba(255,176,0,0.5); }}
    .glow-text-secondary {{ color: var(--cyan);   text-shadow: 0 0 10px rgba(0,229,255,0.5); }}
    .glow-text-success   {{ color: var(--green);  text-shadow: 0 0 10px rgba(0,255,102,0.5); }}
    .glow-text-danger    {{ color: var(--red);    text-shadow: 0 0 10px rgba(255,51,102,0.5); }}

    /* Streamlit native metric */
    [data-testid="stMetric"] {{
        background: var(--term-panel-2);
        border: 1px solid var(--border-amber);
        border-radius: 2px;
        padding: 14px 16px;
        position: relative;
        overflow: hidden;
    }}
    [data-testid="stMetric"]::before {{
        content: '';
        position: absolute; top: 0; left: 0; bottom: 0; width: 2px;
        background: var(--amber);
        box-shadow: 0 0 12px var(--amber);
    }}
    [data-testid="stMetricLabel"] {{
        color: var(--text-dim) !important;
        font-size: 0.7rem !important;
        text-transform: uppercase;
        letter-spacing: 2px;
        font-weight: 600 !important;
        font-family: {FONTS["mono"]} !important;
    }}
    [data-testid="stMetricValue"] {{
        color: var(--amber) !important;
        font-family: {FONTS["mono"]} !important;
        font-weight: 700 !important;
        text-shadow: 0 0 14px rgba(255,176,0,0.4);
    }}
    [data-testid="stMetricDelta"] svg {{ display: none; }}

    /* ════════════════════════════════════════════════════════════════════
       BUTTONS  •  square, amber, terminal-style
    ════════════════════════════════════════════════════════════════════ */
    .stButton > button,
    .stFormSubmitButton > button,
    button[kind="primary"],
    [data-testid="stBaseButton-primary"],
    button[kind="secondary"],
    [data-testid="stBaseButton-secondary"] {{
        width: 100%;
        background: transparent !important;
        color: var(--amber) !important;
        border: 1px solid var(--amber) !important;
        padding: 10px 22px !important;
        border-radius: 2px !important;
        font-family: {FONTS["mono"]} !important;
        font-weight: 700 !important;
        font-size: 0.82rem !important;
        letter-spacing: 2.5px !important;
        text-transform: uppercase !important;
        position: relative;
        overflow: hidden;
        cursor: pointer;
        transition: all 0.18s ease !important;
        box-shadow: inset 0 0 0 1px transparent, 0 0 0 0 rgba(255,176,0,0) !important;
    }}
    .stButton > button::before,
    .stFormSubmitButton > button::before {{
        content: '';
        position: absolute;
        top: 0; left: -100%;
        width: 100%; height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,176,0,0.25), transparent);
        transition: left 0.45s ease;
    }}
    .stButton > button:hover,
    .stFormSubmitButton > button:hover,
    button[kind="primary"]:hover,
    [data-testid="stBaseButton-primary"]:hover,
    button[kind="secondary"]:hover,
    [data-testid="stBaseButton-secondary"]:hover {{
        background: rgba(255,176,0,0.10) !important;
        color: #FFE08A !important;
        box-shadow:
            inset 0 0 0 1px var(--amber),
            0 0 24px rgba(255,176,0,0.35) !important;
        transform: translateY(-1px) !important;
        text-shadow: 0 0 8px rgba(255,176,0,0.6);
    }}
    .stButton > button:hover::before,
    .stFormSubmitButton > button:hover::before {{ left: 100%; }}
    .stButton > button:active,
    .stFormSubmitButton > button:active {{ transform: translateY(0) !important; }}

    /* Primary variant = solid amber */
    button[kind="primary"],
    [data-testid="stBaseButton-primary"] {{
        background: var(--amber) !important;
        color: #000 !important;
        border-color: var(--amber) !important;
        box-shadow: 0 0 18px rgba(255,176,0,0.45) !important;
    }}
    button[kind="primary"]:hover,
    [data-testid="stBaseButton-primary"]:hover {{
        background: var(--amber-soft) !important;
        color: #000 !important;
        box-shadow: 0 0 32px rgba(255,176,0,0.7) !important;
        text-shadow: none !important;
    }}

    /* ════════════════════════════════════════════════════════════════════
       INPUTS  •  terminal prompt look
    ════════════════════════════════════════════════════════════════════ */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input,
    .stTextArea > div > div > textarea,
    .stSelectbox > div > div,
    .stMultiSelect > div > div {{
        background: rgba(0,0,0,0.7) !important;
        border: 1px solid var(--border-amber) !important;
        border-radius: 2px !important;
        color: var(--amber) !important;
        font-family: {FONTS["mono"]} !important;
        font-size: 0.92rem !important;
        padding: 11px 14px !important;
        transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
        caret-color: var(--amber);
    }}
    .stTextInput > div > div > input:focus,
    .stNumberInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus {{
        border-color: var(--amber) !important;
        box-shadow:
            inset 0 0 0 1px var(--amber),
            0 0 18px rgba(255,176,0,0.25) !important;
        outline: none !important;
    }}
    .stTextInput > div > div > input::placeholder,
    .stNumberInput > div > div > input::placeholder,
    .stTextArea > div > div > textarea::placeholder {{
        color: rgba(255,176,0,0.25) !important;
    }}
    .stTextInput > label,
    .stNumberInput > label,
    .stSelectbox > label,
    .stMultiSelect > label,
    .stSlider > label,
    .stCheckbox > label,
    .stRadio > label {{
        color: var(--text-dim) !important;
        font-family: {FONTS["mono"]} !important;
        font-size: 0.72rem !important;
        font-weight: 600 !important;
        letter-spacing: 2px !important;
        text-transform: uppercase !important;
        margin-bottom: 4px !important;
    }}

    /* Slider */
    .stSlider > div > div > div > div {{ background: var(--amber) !important; }}
    .stSlider [data-testid="stThumbValue"] {{
        color: var(--amber) !important;
        background: rgba(0,0,0,0.85) !important;
        border: 1px solid var(--amber) !important;
        font-family: {FONTS["mono"]} !important;
    }}

    /* ════════════════════════════════════════════════════════════════════
       DIVIDERS
    ════════════════════════════════════════════════════════════════════ */
    .quantum-divider {{
        height: 1px;
        background: linear-gradient(90deg,
            transparent 0%,
            rgba(255,176,0,0.25) 30%,
            var(--amber) 50%,
            rgba(255,176,0,0.25) 70%,
            transparent 100%);
        margin: 2rem 0;
        position: relative;
    }}
    .quantum-divider::before, .quantum-divider::after {{
        content: '';
        position: absolute; top: -2px;
        width: 5px; height: 5px;
        background: var(--amber);
        box-shadow: 0 0 8px var(--amber);
    }}
    .quantum-divider::before {{ left: calc(50% - 60px); }}
    .quantum-divider::after  {{ left: calc(50% + 60px); }}

    /* ════════════════════════════════════════════════════════════════════
       SECTION HEADERS  •  Terminal command prompt
    ════════════════════════════════════════════════════════════════════ */
    .section-header {{
        font-family: {FONTS["mono"]};
        font-size: 0.95rem;
        font-weight: 700;
        margin: 1rem 0 1rem;
        color: var(--amber);
        text-transform: uppercase;
        letter-spacing: 3px;
        border-bottom: 1px solid var(--border-amber);
        padding: 8px 0 8px 24px;
        position: relative;
        text-shadow: 0 0 12px rgba(255,176,0,0.4);
    }}
    .section-header::before {{
        content: '> ';
        position: absolute;
        left: 0;
        color: var(--green);
        font-weight: 700;
    }}
    .section-header::after {{
        content: '_';
        margin-left: 6px;
        color: var(--amber);
        animation: blink 1s steps(2) infinite;
    }}

    /* ════════════════════════════════════════════════════════════════════
       BEAT-S&P BADGE  •  terminal status pill
    ════════════════════════════════════════════════════════════════════ */
    .beat-spy-badge {{
        display: inline-flex;
        align-items: center;
        gap: 10px;
        padding: 10px 22px;
        border-radius: 2px;
        font-family: {FONTS["mono"]};
        font-weight: 700;
        font-size: 0.95rem;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        position: relative;
    }}
    .beat-spy-badge.success {{
        background: rgba(0,255,102,0.08);
        border: 1px solid var(--green);
        color: var(--green);
        text-shadow: 0 0 10px rgba(0,255,102,0.5);
        box-shadow: 0 0 24px rgba(0,255,102,0.15);
    }}
    .beat-spy-badge.failure {{
        background: rgba(255,51,102,0.08);
        border: 1px solid var(--red);
        color: var(--red);
        text-shadow: 0 0 10px rgba(255,51,102,0.5);
        box-shadow: 0 0 24px rgba(255,51,102,0.15);
    }}

    /* ════════════════════════════════════════════════════════════════════
       ALERTS  •  remap to terminal log lines
    ════════════════════════════════════════════════════════════════════ */
    [data-testid="stAlert"] {{
        background: rgba(0,0,0,0.85) !important;
        border: 1px solid var(--border-amber) !important;
        border-radius: 2px !important;
        font-family: {FONTS["mono"]} !important;
        font-size: 0.85rem !important;
        border-left: 3px solid var(--amber) !important;
    }}
    [data-testid="stAlert"] p {{ color: var(--text) !important; font-family: {FONTS["mono"]} !important; }}

    /* ════════════════════════════════════════════════════════════════════
       DATAFRAMES / TABLES
    ════════════════════════════════════════════════════════════════════ */
    .stDataFrame, [data-testid="stDataFrame"] {{
        border: 1px solid var(--border-amber);
        border-radius: 2px;
        overflow: hidden;
    }}

    /* ════════════════════════════════════════════════════════════════════
       HIDE STREAMLIT CHROME  •  including runtime "Running fn()" status
    ════════════════════════════════════════════════════════════════════ */
    [data-testid="stDecoration"],
    [data-testid="stToolbar"],
    [data-testid="stStatusWidget"],
    [data-testid="stConnectionStatus"],
    [data-testid="stSpinner"],
    [data-testid="stSpinnerContainer"],
    .stSpinner,
    #MainMenu, footer {{
        visibility: hidden !important;
        display: none !important;
    }}
    header {{ background: transparent !important; box-shadow: none !important; }}

    /* ════════════════════════════════════════════════════════════════════
       UTILITY  •  shared terminal building blocks
    ════════════════════════════════════════════════════════════════════ */
    .term-panel {{
        background: var(--term-panel);
        border: 1px solid var(--border-amber);
        border-radius: 2px;
        padding: 16px 18px;
        position: relative;
    }}
    .term-panel-title {{
        position: absolute;
        top: -8px; left: 12px;
        background: #000;
        padding: 0 8px;
        font-family: {FONTS["mono"]};
        font-size: 0.65rem;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: var(--amber);
    }}
    .term-cursor {{
        display: inline-block;
        width: 9px; height: 1em;
        background: var(--amber);
        vertical-align: text-bottom;
        margin-left: 4px;
        animation: blink 1s steps(2) infinite;
        box-shadow: 0 0 10px var(--amber);
    }}
    .text-amber  {{ color: var(--amber);  text-shadow: 0 0 8px rgba(255,176,0,0.45); }}
    .text-green  {{ color: var(--green);  text-shadow: 0 0 8px rgba(0,255,102,0.45); }}
    .text-red    {{ color: var(--red);    text-shadow: 0 0 8px rgba(255,51,102,0.45); }}
    .text-cyan   {{ color: var(--cyan);   text-shadow: 0 0 8px rgba(0,229,255,0.45); }}
    .text-dim    {{ color: var(--text-dim); }}

    /* ════════════════════════════════════════════════════════════════════
       ANIMATIONS  •  shared keyframes
    ════════════════════════════════════════════════════════════════════ */
    @keyframes blink {{
        0%, 50% {{ opacity: 1; }}
        51%, 100% {{ opacity: 0; }}
    }}
    @keyframes flicker {{
        0%, 19%, 21%, 23%, 25%, 54%, 56%, 100% {{
            opacity: 1; text-shadow: 0 0 14px currentColor;
        }}
        20%, 24%, 55% {{ opacity: 0.5; text-shadow: none; }}
    }}
    @keyframes pulse-glow {{
        0%, 100% {{ box-shadow: 0 0 0 0 rgba(255,176,0,0.45); }}
        50%      {{ box-shadow: 0 0 32px 6px rgba(255,176,0,0.18); }}
    }}
    @keyframes fadeUp {{
        from {{ opacity: 0; transform: translateY(18px); }}
        to   {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes fadeIn {{
        from {{ opacity: 0; }}
        to   {{ opacity: 1; }}
    }}
    @keyframes slideRight {{
        from {{ opacity: 0; transform: translateX(-30px); }}
        to   {{ opacity: 1; transform: translateX(0); }}
    }}
    @keyframes typeIn {{
        from {{ width: 0; }}
        to   {{ width: 100%; }}
    }}
    @keyframes tickerScroll {{
        0%   {{ transform: translateX(0); }}
        100% {{ transform: translateX(-50%); }}
    }}
    @keyframes glitch {{
        0%, 100% {{ transform: translate(0); }}
        20%  {{ transform: translate(-1px, 1px); }}
        40%  {{ transform: translate(-1px, -1px); }}
        60%  {{ transform: translate(1px, 1px); }}
        80%  {{ transform: translate(1px, -1px); }}
    }}

    .anim-fade-up   {{ animation: fadeUp 0.55s cubic-bezier(.2,.7,.2,1) both; }}
    .anim-fade-in   {{ animation: fadeIn 0.6s ease both; }}
    .anim-slide     {{ animation: slideRight 0.55s cubic-bezier(.2,.7,.2,1) both; }}
    .anim-flicker   {{ animation: flicker 4s linear infinite; }}
    .anim-glitch:hover {{ animation: glitch 0.25s steps(2) infinite; }}

    /* Stagger helpers */
    .delay-1 {{ animation-delay: 0.10s; }}
    .delay-2 {{ animation-delay: 0.22s; }}
    .delay-3 {{ animation-delay: 0.34s; }}
    .delay-4 {{ animation-delay: 0.46s; }}
    .delay-5 {{ animation-delay: 0.58s; }}
    .delay-6 {{ animation-delay: 0.70s; }}

    /* ════════════════════════════════════════════════════════════════════
       SIDEBAR TOGGLE  •  re-style Streamlit's native expand/collapse buttons
       (we no longer ship a custom toggle — that script broke the native ones)
    ════════════════════════════════════════════════════════════════════ */

    /* ────────────────────────────────────────────────────────────────
       PERSISTENT CUSTOM TOGGLE BUTTON
       Streamlit's native chevron auto-hides; we ship our own button that
       is permanently visible and clicks whatever Streamlit control is
       currently in the DOM. JS injects it on every page load.
    ──────────────────────────────────────────────────────────────── */
    #paas-sb-toggle {{
        position: fixed !important;
        top: 14px;
        left: 14px;
        z-index: 99999;
        width: 42px;
        height: 42px;
        background: rgba(0, 0, 0, 0.9);
        border: 1px solid var(--amber);
        color: var(--amber);
        font-family: {FONTS["mono"]};
        font-size: 1.2rem;
        font-weight: 700;
        cursor: pointer;
        border-radius: 2px;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 0 18px rgba(255,176,0,0.4);
        transition: background 0.15s ease, box-shadow 0.15s ease, transform 0.15s ease;
        animation: pulse-glow 2.6s ease-in-out infinite;
    }}
    #paas-sb-toggle:hover {{
        background: rgba(255,176,0,0.18);
        box-shadow: 0 0 28px rgba(255,176,0,0.7);
        transform: scale(1.05);
    }}
    #paas-sb-toggle:active {{ transform: scale(0.95); }}
    #paas-sb-toggle::before {{ content: '☰'; }}
    /* Hide native collapsedControl since we have our own */
    [data-testid="collapsedControl"] {{ display: none !important; }}

    /* The native collapse button INSIDE the sidebar header */
    [data-testid="stSidebarCollapseButton"] {{
        pointer-events: auto !important;
    }}
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebar"] button[kind="header"],
    [data-testid="stSidebar"] [data-testid="baseButton-header"] {{
        background: rgba(0,0,0,0.55) !important;
        border: 1px solid rgba(255,176,0,0.35) !important;
        color: var(--amber) !important;
        border-radius: 2px !important;
        transition: all 0.15s ease !important;
    }}
    [data-testid="stSidebarCollapseButton"] button:hover,
    [data-testid="stSidebar"] button[kind="header"]:hover {{
        background: rgba(255,176,0,0.12) !important;
        box-shadow: 0 0 16px rgba(255,176,0,0.35) !important;
    }}
    [data-testid="stSidebarCollapseButton"] svg,
    [data-testid="stSidebar"] button[kind="header"] svg {{
        color: var(--amber) !important;
    }}

</style>
<script>
(function() {{
    /* ── 1. Wipe persisted sidebar state on every load ──────────────── */
    try {{
        for (var i = localStorage.length - 1; i >= 0; i--) {{
            var k = localStorage.key(i);
            if (k && k.toLowerCase().indexOf('sidebarcollapsed') !== -1) {{
                localStorage.removeItem(k);
            }}
        }}
    }} catch (e) {{}}

    /* ── 2. Helper — try every known Streamlit selector for the
            sidebar collapse/expand button and dispatch a real click on it.
            In Streamlit 1.38+ the testid is "stSidebarCollapseButton" and
            it sits on the button itself, inside the sidebar header. When
            collapsed the entire sidebar is translateX'd off-screen but the
            button remains in the DOM. ───────────────────────────────── */
    function findToggleButton() {{
        var selectors = [
            'button[data-testid="stSidebarCollapseButton"]',  // 1.38+ modern
            '[data-testid="stSidebarCollapseButton"]',         // wrapper variant
            '[data-testid="stSidebarHeader"] button',          // header child
            '[data-testid="collapsedControl"] button',         // legacy ≤1.37
            'button[kind="headerNoPadding"]',                  // older builds
            'button[aria-label*="sidebar" i]',
            'button[aria-label*="collapse" i]'
        ];
        for (var i = 0; i < selectors.length; i++) {{
            var el = document.querySelector(selectors[i]);
            if (el) return el;
        }}
        return null;
    }}

    function fireClick(el) {{
        /* Real MouseEvent so React's synthetic event system picks it up
           even if the element is off-screen (translated sidebar). */
        try {{
            ['mousedown', 'mouseup', 'click'].forEach(function(type) {{
                el.dispatchEvent(new MouseEvent(type, {{
                    bubbles: true, cancelable: true, view: window
                }}));
            }});
        }} catch (e) {{
            try {{ el.click(); }} catch (ex) {{}}
        }}
    }}

    function toggleSidebar(e) {{
        if (e) {{ e.preventDefault(); e.stopPropagation(); }}
        var btn = findToggleButton();
        if (btn) {{
            fireClick(btn);
            return;
        }}
        /* Fallback — flip localStorage and reload */
        try {{
            var found = false;
            for (var i = 0; i < localStorage.length; i++) {{
                var k = localStorage.key(i);
                if (k && k.toLowerCase().indexOf('sidebarcollapsed') !== -1) {{
                    var cur = localStorage.getItem(k);
                    localStorage.setItem(k, cur === 'true' ? 'false' : 'true');
                    found = true;
                }}
            }}
            if (!found) {{
                /* No key yet — write a permissive guess */
                localStorage.setItem('stSidebarCollapsed-/v2', 'false');
            }}
            window.location.reload();
        }} catch (ex) {{}}
    }}

    /* ── 3. Inject the persistent amber toggle button ──────────────── */
    function injectButton() {{
        if (document.getElementById('paas-sb-toggle')) return;
        var btn = document.createElement('button');
        btn.id = 'paas-sb-toggle';
        btn.type = 'button';
        btn.title = 'Toggle sidebar';
        btn.setAttribute('aria-label', 'Toggle sidebar');
        btn.addEventListener('click', toggleSidebar);
        document.body.appendChild(btn);
    }}

    function init() {{
        injectButton();
        try {{
            new MutationObserver(injectButton).observe(
                document.body, {{ childList: true }}
            );
        }} catch (e) {{}}
    }}

    if (document.readyState === 'loading') {{
        document.addEventListener('DOMContentLoaded', init);
    }} else {{
        init();
    }}
    /* Belt & suspenders during first few seconds */
    var ticks = 0;
    var interval = setInterval(function() {{
        injectButton();
        if (++ticks > 30) clearInterval(interval);
    }}, 100);
}})();
</script>
"""
