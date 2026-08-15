"""
PAAS — Sign In Page  (Bloomberg Terminal Edition)
==================================================

Terminal authentication shell. Black screen, amber prompt, blinking cursor,
boot-style entrance, fake auth packet preview.
"""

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

from gui.database import login_user
from gui.styles import get_custom_css

# ═══════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG  ── must be the very first Streamlit call
# ═══════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="PAAS // AUTH",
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
/* Center the form in a tight column */
[data-testid="stMainBlockContainer"] {
    max-width: 520px !important;
    margin: 1.5rem auto 2rem !important;
    padding: 0 !important;
    background: transparent !important;
}

/* ════════════════════════════════════════════════════════════════════
   TERMINAL FRAME wraps the entire auth card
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
    padding: 38px 36px 28px;
    box-shadow:
        0 0 0 1px rgba(255,176,0,0.18),
        0 0 60px rgba(255,176,0,0.10),
        inset 0 0 80px rgba(255,176,0,0.04);
    animation: fadeUp 0.6s cubic-bezier(.2,.7,.2,1) both;
}

/* Top frame label */
.auth-frame::before {
    content: '◆  PAAS · AUTH_TERMINAL  ◆';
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

/* Top-right session marker */
.auth-frame::after {
    content: 'SESSION /a8f4c2';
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
    font-size: 1.7rem;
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
    margin: 0 0 26px;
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
   FORM INPUT OVERRIDES inside the frame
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

/* Field row separator */
.auth-divider {
    height: 1px;
    background: linear-gradient(90deg,
        transparent, rgba(255,176,0,0.18), transparent);
    margin: 14px 0;
}

/* ════════════════════════════════════════════════════════════════════
   META FOOTER
════════════════════════════════════════════════════════════════════ */
.auth-meta {
    margin-top: 18px;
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

/* Footer prompt */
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
        "&gt; auth.term</p>",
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
#  AUTH FRAME OPEN
# ═══════════════════════════════════════════════════════════════════════════

st.markdown('<div class="auth-frame">', unsafe_allow_html=True)

st.markdown(
    """
<div class="auth-cmd">
    <span class="prompt">paas@auth:~$</span>
    <span class="cmd">./login --secure --session=new</span>
</div>
<div class="auth-log"><span class="dim">[ * ]</span>&nbsp; Establishing secure channel ............ <span class="ok">OK</span></div>
<div class="auth-log"><span class="dim">[ * ]</span>&nbsp; Encryption handshake AES-256 ........... <span class="ok">OK</span></div>
<div class="auth-log"><span class="dim">[ * ]</span>&nbsp; Awaiting credentials ................... <span class="ok">READY</span></div>

<div class="auth-title">// SIGN IN</div>
<div class="auth-subtitle">
    enter credentials to access terminal<span class="cursor"></span>
</div>
    """,
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════════
#  MESSAGE PLACEHOLDER  (rendered above the form so errors appear in-card)
# ═══════════════════════════════════════════════════════════════════════════

msg_slot = st.empty()


# ═══════════════════════════════════════════════════════════════════════════
#  SIGN-IN FORM
# ═══════════════════════════════════════════════════════════════════════════

with st.form("paas_signin_form", clear_on_submit=False):
    email = st.text_input(
        "EMAIL  /  USER_ID",
        placeholder="you@example.com",
        key="signin_email",
    )
    password = st.text_input(
        "PASSWORD",
        type="password",
        placeholder="••••••••••••",
        key="signin_password",
    )
    submitted = st.form_submit_button(
        "▶  AUTHENTICATE",
        use_container_width=True,
        type="primary",
    )


# ═══════════════════════════════════════════════════════════════════════════
#  META FOOTER INSIDE FRAME
# ═══════════════════════════════════════════════════════════════════════════

st.markdown(
    """
<div class="auth-meta">
    <span>▌ encryption&nbsp;&nbsp;<span class="ok">aes-256-cbc</span></span>
    <span>▌ packet&nbsp;&nbsp;<span class="ok">signed</span></span>
    <span>▌ status&nbsp;&nbsp;<span class="ok">ready</span></span>
</div>
    """,
    unsafe_allow_html=True,
)

# Close frame
st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  FORM PROCESSING
# ═══════════════════════════════════════════════════════════════════════════

if submitted:
    if not email.strip():
        msg_slot.error("⚠  ERROR :: EMAIL_REQUIRED")
    elif not password:
        msg_slot.error("⚠  ERROR :: PASSWORD_REQUIRED")
    else:
        result = login_user(email.strip(), password)

        if result.get("success"):
            st.session_state.user_id = result["user_id"]
            st.session_state.user_email = result["email"]
            st.session_state.user_name = result["name"]

            msg_slot.success(f"✓  AUTH_OK :: SESSION_GRANTED → {result['name'].upper()}")

            create_page = Path(__file__).parent / "3_Create_Portfolio.py"
            if create_page.exists():
                st.switch_page("pages/3_Create_Portfolio.py")
            else:
                st.switch_page("app.py")
        else:
            msg_slot.error(
                f"⚠  AUTH_FAIL :: {result.get('error', 'INVALID CREDENTIALS').upper()}"
            )


# ═══════════════════════════════════════════════════════════════════════════
#  CTA TO SIGN UP (outside frame)
# ═══════════════════════════════════════════════════════════════════════════

st.markdown(
    '<p class="auth-footer-text">// no account ?  request terminal access</p>',
    unsafe_allow_html=True,
)

_, nav_col, _ = st.columns([1, 3, 1])
with nav_col:
    if st.button(
        "▶  CREATE_ACCOUNT",
        use_container_width=True,
        key="nav_to_signup",
    ):
        st.switch_page("pages/2_Sign_Up.py")

st.markdown(
    '<div class="auth-brand"><span class="amb">◆ PAAS</span> · predictive_asset_allocation.term</div>',
    unsafe_allow_html=True,
)
