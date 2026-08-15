"""
PAAS — Sign Up Page  (Bloomberg Terminal Edition)
==================================================

Terminal registration shell. Boot lines, amber prompts, blinking cursor,
strength meter as a CRT bar, live validation hints in monospaced log style.
"""

import re
import sys
from pathlib import Path

# ── Path setup ── add the project root (data/) so `gui.*` imports resolve ────
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


# ═══════════════════════════════════════════════════════════════════════════
#  STUB CLASSES
# ═══════════════════════════════════════════════════════════════════════════


class PCABasedRiskScorer:
    def __init__(self, df=None):
        self.df = df


class EmpiricalCorrelationScorer:
    def __init__(self, df=None):
        self.df = df


# ── Standard imports ─────────────────────────────────────────────────────────
import streamlit as st

from gui.database import register_user
from gui.styles import get_custom_css

# ═══════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="PAAS // REGISTER",
    page_icon="◆",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# ═══════════════════════════════════════════════════════════════════════════
#  GLOBAL THEME
# ═══════════════════════════════════════════════════════════════════════════

st.markdown(get_custom_css(), unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  AUTH-PAGE CSS
# ═══════════════════════════════════════════════════════════════════════════

AUTH_CSS = """
<style>
[data-testid="stMainBlockContainer"] {
    max-width: 540px !important;
    margin: 1.5rem auto 2rem !important;
    padding: 0 !important;
    background: transparent !important;
}

/* ════════════════════════════════════════════════════════════════════
   TERMINAL FRAME
════════════════════════════════════════════════════════════════════ */
.auth-frame {
    position: relative;
    border: 1px solid var(--amber);
    background:
        repeating-linear-gradient(90deg,
            rgba(255,176,0,0.025) 0,
            rgba(255,176,0,0.025) 1px,
            transparent 1px, transparent 48px),
        rgba(0,0,0,0.96);
    border-radius: 2px;
    padding: 36px 34px 26px;
    box-shadow:
        0 0 0 1px rgba(255,176,0,0.18),
        0 0 60px rgba(255,176,0,0.10),
        inset 0 0 80px rgba(255,176,0,0.04);
    animation: fadeUp 0.6s cubic-bezier(.2,.7,.2,1) both;
}
.auth-frame::before {
    content: '◆  PAAS · REGISTRATION_TERMINAL  ◆';
    position: absolute;
    top: -10px; left: 18px;
    background: #000;
    padding: 0 12px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 3px;
    color: var(--amber);
    text-shadow: 0 0 10px rgba(255,176,0,0.5);
}
.auth-frame::after {
    content: 'SESSION /n8e3f1';
    position: absolute;
    top: -10px; right: 20px;
    background: #000;
    padding: 0 10px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 2.5px;
    color: var(--green);
}

/* ════════════════════════════════════════════════════════════════════
   HEADER BLOCK
════════════════════════════════════════════════════════════════════ */
.auth-cmd {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    letter-spacing: 1.5px;
    margin: 0 0 8px;
}
.auth-cmd .prompt { color: var(--cyan); }
.auth-cmd .cmd    { color: var(--green); text-shadow: 0 0 6px rgba(0,255,102,0.3); }

.auth-log {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 1px;
    margin: 0 0 6px;
    opacity: 0;
    animation: fadeUp 0.4s ease forwards;
}
.auth-log:nth-of-type(1) { animation-delay: 0.15s; }
.auth-log:nth-of-type(2) { animation-delay: 0.30s; }
.auth-log:nth-of-type(3) { animation-delay: 0.45s; }
.auth-log .ok { color: var(--green); }
.auth-log .dim { color: var(--text-dim); }

.auth-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.65rem;
    font-weight: 800;
    color: var(--amber);
    text-transform: uppercase;
    letter-spacing: 4px;
    margin: 18px 0 4px;
    text-shadow: 0 0 18px rgba(255,176,0,0.45);
    animation: fadeUp 0.6s ease 0.5s both;
}
.auth-subtitle {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--text-dim);
    letter-spacing: 1.5px;
    margin: 0 0 22px;
    animation: fadeUp 0.6s ease 0.6s both;
}
.auth-subtitle .cursor {
    display: inline-block;
    width: 8px; height: 0.95em;
    background: var(--amber);
    vertical-align: text-bottom;
    margin-left: 4px;
    animation: blink 1s steps(2) infinite;
    box-shadow: 0 0 10px var(--amber);
}

/* ════════════════════════════════════════════════════════════════════
   INPUT LABELS
════════════════════════════════════════════════════════════════════ */
.auth-frame .stTextInput > label {
    color: var(--green) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.68rem !important;
    letter-spacing: 2.5px !important;
    text-transform: uppercase !important;
}
.auth-frame .stTextInput > label::before {
    content: '> ';
    color: var(--cyan);
    margin-right: 2px;
}

/* ════════════════════════════════════════════════════════════════════
   PASSWORD STRENGTH METER
════════════════════════════════════════════════════════════════════ */
.pw-meter-wrap {
    margin: 8px 0 2px;
    font-family: 'JetBrains Mono', monospace;
}
.pw-meter-bar {
    height: 4px;
    transition: width 0.3s ease, background 0.3s ease, box-shadow 0.3s ease;
}
.pw-meter-bg {
    background: rgba(255,176,0,0.08);
    border: 1px solid rgba(255,176,0,0.15);
    height: 6px; overflow: hidden;
}
.pw-meter-label {
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 2.5px;
    margin-top: 4px;
    text-transform: uppercase;
}

/* ════════════════════════════════════════════════════════════════════
   VALIDATION HINTS
════════════════════════════════════════════════════════════════════ */
.hint-ok, .hint-err, .hint-neu {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    margin-top: 3px;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
}
.hint-ok  { color: var(--green); text-shadow: 0 0 6px rgba(0,255,102,0.4); }
.hint-err { color: var(--red);   text-shadow: 0 0 6px rgba(255,51,102,0.4); }
.hint-neu { color: var(--text-dim); }

/* ════════════════════════════════════════════════════════════════════
   FEATURE TEASER LIST
════════════════════════════════════════════════════════════════════ */
.feature-list {
    display: flex; flex-direction: column;
    gap: 4px;
    margin: 4px 0 16px;
    padding: 10px 12px;
    border: 1px dashed rgba(255,176,0,0.18);
    border-radius: 2px;
    background: rgba(255,176,0,0.025);
}
.feature-item {
    display: flex; align-items: center; gap: 9px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: var(--text-dim);
    letter-spacing: 0.8px;
}
.feature-item .check {
    color: var(--green);
    font-size: 0.85rem;
    text-shadow: 0 0 6px rgba(0,255,102,0.4);
}

/* ════════════════════════════════════════════════════════════════════
   META FOOTER
════════════════════════════════════════════════════════════════════ */
.auth-meta {
    margin-top: 16px;
    padding: 10px 14px;
    border: 1px dashed rgba(255,176,0,0.18);
    border-radius: 2px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 1.5px;
    color: var(--text-dim);
    display: flex; justify-content: space-between;
    text-transform: uppercase;
}
.auth-meta .ok { color: var(--green); }

.auth-footer-text {
    text-align: center;
    color: var(--text-dim);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 1.5px;
    margin: 22px 0 10px;
    text-transform: uppercase;
}
.auth-brand {
    text-align: center;
    color: var(--text-dimmer);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-top: 18px;
}
.auth-brand .amb { color: var(--amber); }
</style>
"""

st.markdown(AUTH_CSS, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown('<div class="sidebar-header">◆ PAAS</div>', unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#7A7A7A;font-family:JetBrains Mono;font-size:0.62rem;"
        "letter-spacing:2px;text-transform:uppercase;margin:0 0 0.8rem;'>"
        "&gt; register.term</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.page_link("app.py", label="◆  HOME")
    st.page_link("pages/1_Sign_In.py", label="▶  SIGN IN")
    st.page_link("pages/2_Sign_Up.py", label="▶  SIGN UP")

    if st.session_state.get("user_id"):
        st.markdown("---")
        create_page = Path(__file__).parent / "3_Create_Portfolio.py"
        my_page = Path(__file__).parent / "4_My_Portfolios.py"
        if create_page.exists():
            st.page_link("pages/3_Create_Portfolio.py", label="▶  CREATE PORTFOLIO")
        if my_page.exists():
            st.page_link("pages/4_My_Portfolios.py", label="▶  MY PORTFOLIOS")


# ═══════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════════════

_EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")


def _valid_email(value: str) -> bool:
    return bool(_EMAIL_RE.match(value.strip()))


def _password_strength(pw: str) -> tuple[int, str, str]:
    """Score 0-4, label, hex color (terminal palette)."""
    if not pw:
        return 0, "", "#7A7A7A"

    score = 0
    if len(pw) >= 8:
        score += 1
    if re.search(r"\d", pw):
        score += 1
    if re.search(r"[a-z]", pw):
        score += 1
    if re.search(r"[A-Z!@#$%^&*()_+\-=\[\]{};':\"\\|,.<>\/?]", pw):
        score += 1

    labels = ["", "[ WEAK ]", "[ FAIR ]", "[ GOOD ]", "[ STRONG ]"]
    colours = ["#7A7A7A", "#FF3366", "#FFB000", "#00E5FF", "#00FF66"]
    return score, labels[score], colours[score]


# ═══════════════════════════════════════════════════════════════════════════
#  AUTH FRAME OPEN
# ═══════════════════════════════════════════════════════════════════════════

st.markdown('<div class="auth-frame">', unsafe_allow_html=True)

st.markdown(
    """
<div class="auth-cmd">
    <span class="prompt">paas@register:~$</span>
    <span class="cmd">./create_account --tier=trader --provision</span>
</div>
<div class="auth-log"><span class="dim">[ * ]</span>&nbsp; Allocating user namespace .............. <span class="ok">OK</span></div>
<div class="auth-log"><span class="dim">[ * ]</span>&nbsp; Provisioning ML pipeline ............... <span class="ok">OK</span></div>
<div class="auth-log"><span class="dim">[ * ]</span>&nbsp; Awaiting registration packet ........... <span class="ok">READY</span></div>

<div class="auth-title">// CREATE ACCOUNT</div>
<div class="auth-subtitle">
    initialise trader profile · ~ 2 min onboarding<span class="cursor"></span>
</div>
    """,
    unsafe_allow_html=True,
)


# ── Feature teaser inside frame ──────────────────────────────────────────────
st.markdown(
    """
<div class="feature-list">
    <div class="feature-item">
        <span class="check">◆</span>
        <span>PERSONALISED ML RISK SCORING ON YOUR FINANCIAL PROFILE</span>
    </div>
    <div class="feature-item">
        <span class="check">◆</span>
        <span>OPTIMIZED S&amp;P 500 ALLOCATION · GROWTH / VALUE / QUALITY</span>
    </div>
    <div class="feature-item">
        <span class="check">◆</span>
        <span>REAL BACKTEST vs S&amp;P 500 · FULL PERFORMANCE SUITE</span>
    </div>
</div>
    """,
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════════
#  MESSAGE PLACEHOLDER
# ═══════════════════════════════════════════════════════════════════════════

msg_slot = st.empty()


# ═══════════════════════════════════════════════════════════════════════════
#  SIGN-UP FORM
# ═══════════════════════════════════════════════════════════════════════════

with st.form("paas_signup_form", clear_on_submit=False):
    name = st.text_input(
        "FULL NAME",
        placeholder="JANE SMITH",
        key="signup_name",
    )

    email = st.text_input(
        "EMAIL  /  USER_ID",
        placeholder="you@example.com",
        key="signup_email",
    )

    password = st.text_input(
        "PASSWORD",
        type="password",
        placeholder="MINIMUM 6 CHARACTERS",
        key="signup_password",
    )

    confirm = st.text_input(
        "CONFIRM PASSWORD",
        type="password",
        placeholder="REPEAT PASSWORD",
        key="signup_confirm",
    )

    # ── Live password-strength bar (terminal style) ──────────────────────
    if password:
        score, label, colour = _password_strength(password)
        bar_pct = score * 25
        st.markdown(
            f'<div class="pw-meter-wrap">'
            f'<div class="pw-meter-bg">'
            f'<div class="pw-meter-bar" style="width:{bar_pct}%;background:{colour};'
            f'box-shadow:0 0 12px {colour};"></div>'
            f"</div>"
            f'<div class="pw-meter-label" style="color:{colour};text-shadow:0 0 8px {colour};">'
            f"▌ ENTROPY {label}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    # ── Match indicator ──────────────────────────────────────────────────
    if confirm and password:
        if password == confirm:
            st.markdown(
                '<p class="hint-ok">[ OK ] // PASSWORDS_MATCH</p>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<p class="hint-err">[ ERR ] // PASSWORDS_MISMATCH</p>',
                unsafe_allow_html=True,
            )

    submitted = st.form_submit_button(
        "▶  PROVISION ACCOUNT",
        use_container_width=True,
        type="primary",
    )


# ── Meta footer ──────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="auth-meta">
    <span>▌ tier&nbsp;&nbsp;<span class="ok">trader</span></span>
    <span>▌ tls&nbsp;&nbsp;<span class="ok">v1.3</span></span>
    <span>▌ region&nbsp;&nbsp;<span class="ok">global</span></span>
</div>
    """,
    unsafe_allow_html=True,
)

st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  FORM PROCESSING
# ═══════════════════════════════════════════════════════════════════════════

if submitted:
    if not name.strip():
        msg_slot.error("⚠  ERROR :: NAME_REQUIRED")
    elif not email.strip():
        msg_slot.error("⚠  ERROR :: EMAIL_REQUIRED")
    elif not _valid_email(email):
        msg_slot.error("⚠  ERROR :: INVALID_EMAIL_FORMAT")
    elif not password:
        msg_slot.error("⚠  ERROR :: PASSWORD_REQUIRED")
    elif len(password) < 6:
        msg_slot.error("⚠  ERROR :: PASSWORD_TOO_SHORT  (MIN 6 CHARS)")
    elif not confirm:
        msg_slot.error("⚠  ERROR :: CONFIRMATION_REQUIRED")
    elif password != confirm:
        msg_slot.error("⚠  ERROR :: PASSWORDS_DO_NOT_MATCH")
    else:
        result = register_user(
            email=email.strip().lower(),
            password=password,
            name=name.strip(),
        )

        if result.get("success"):
            st.session_state.user_id = result["user_id"]
            st.session_state.user_email = email.strip().lower()
            st.session_state.user_name = name.strip()

            msg_slot.success(
                f"✓  ACCOUNT_OK :: PROVISIONED → {name.strip().upper()}"
            )

            create_page = Path(__file__).parent / "3_Create_Portfolio.py"
            if create_page.exists():
                st.switch_page("pages/3_Create_Portfolio.py")
            else:
                st.switch_page("app.py")
        else:
            msg_slot.error(
                f"⚠  REG_FAIL :: {result.get('error', 'UNKNOWN').upper()}"
            )


# ═══════════════════════════════════════════════════════════════════════════
#  CTA TO SIGN IN
# ═══════════════════════════════════════════════════════════════════════════

st.markdown(
    '<p class="auth-footer-text">// already provisioned ?  resume session</p>',
    unsafe_allow_html=True,
)

_, nav_col, _ = st.columns([1, 3, 1])
with nav_col:
    if st.button(
        "▶  RESUME_SESSION",
        use_container_width=True,
        key="nav_to_signin",
    ):
        st.switch_page("pages/1_Sign_In.py")

st.markdown(
    '<div class="auth-brand"><span class="amb">◆ PAAS</span> · predictive_asset_allocation.term</div>',
    unsafe_allow_html=True,
)
