"""
Header Component - App Header
"""

import streamlit as st


def render_header():
    """
    Render the app header with branding.

    Displays:
    - App title: "Predictive Asset Allocation System"
    - Tagline: "Real-Time AI-Powered Portfolio Optimization"
    """
    st.markdown("""
        <div style="
            position: relative;
            margin-bottom: 2rem;
            padding: 22px 26px 18px;
            border: 1px solid rgba(255, 176, 0, 0.18);
            border-radius: 2px;
            background:
                repeating-linear-gradient(90deg,
                    rgba(255,176,0,0.025) 0,
                    rgba(255,176,0,0.025) 1px,
                    transparent 1px, transparent 42px),
                rgba(0,0,0,0.92);
            box-shadow: 0 0 0 1px rgba(255,176,0,0.10), 0 0 28px rgba(255,176,0,0.06);
            font-family: 'JetBrains Mono', monospace;
            overflow: hidden;
        ">
            <div style="
                position:absolute;top:-9px;left:18px;background:#000;padding:0 10px;
                font-size:0.62rem;letter-spacing:3px;color:#FFB000;
                text-shadow:0 0 8px rgba(255,176,0,0.5);">
                ◆ PAAS · TERMINAL ◆
            </div>
            <div style="
                position:absolute;top:-9px;right:18px;background:#000;padding:0 10px;
                font-size:0.6rem;letter-spacing:2.5px;color:#00FF66;">
                <span style="display:inline-block;width:6px;height:6px;border-radius:50%;
                    background:#00FF66;box-shadow:0 0 6px #00FF66;margin-right:6px;
                    animation:blink 1.4s steps(2) infinite;"></span>LIVE
            </div>
            <div style="
                font-size:0.72rem;color:#00E5FF;letter-spacing:1.5px;margin-bottom:6px;">
                <span style="color:#00FF66;">paas@terminal:~$</span>
                ./predict --asset_alloc --realtime
            </div>
            <h1 style="
                font-family:'JetBrains Mono',monospace;
                font-weight:800;font-size:1.85rem;margin:6px 0 4px;
                letter-spacing:1.5px;color:#E8E8E8;text-transform:uppercase;">
                PREDICTIVE <span style="color:#FFB000;
                    text-shadow:0 0 18px rgba(255,176,0,0.5);">ASSET</span>
                <span style="color:#00E5FF;
                    text-shadow:0 0 18px rgba(0,229,255,0.5);">ALLOCATION</span> SYSTEM
            </h1>
            <p style="color:#7A7A7A;letter-spacing:2.5px;font-weight:500;margin:6px 0 0;
                font-size:0.7rem;text-transform:uppercase;
                font-family:'JetBrains Mono',monospace;">
                // REAL-TIME AI-POWERED PORTFOLIO OPTIMIZATION · v4.2.1
            </p>
        </div>
    """, unsafe_allow_html=True)
