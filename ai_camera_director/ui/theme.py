"""Shared, accessible presentation helpers for the Camera Director UI."""

from html import escape

import streamlit as st


CSS = r"""
<style>
:root {
  --cd-bg: #080a0f;
  --cd-panel: rgba(18, 23, 33, .82);
  --cd-panel-strong: #121722;
  --cd-line: rgba(160, 183, 204, .18);
  --cd-text: #f4f8fb;
  --cd-muted: #9ba8b6;
  --cd-cyan: #55f5d3;
  --cd-lime: #b8ff66;
  --cd-violet: #a78bfa;
}
.stApp {
  background:
    radial-gradient(circle at 76% -8%, rgba(85,245,211,.12), transparent 35rem),
    radial-gradient(circle at 18% 35%, rgba(167,139,250,.08), transparent 32rem),
    var(--cd-bg);
  color: var(--cd-text);
}
.block-container {max-width: 1240px; padding: 2.4rem 2.2rem 5rem;}
html, body, .stApp,
.stApp button, .stApp input, .stApp select, .stApp textarea {
  font-family: Inter, "Avenir Next", "Segoe UI", sans-serif;
}
p, li, [data-testid="stMarkdownContainer"] {font-size: 1rem; line-height: 1.65;}
h1, h2, h3 {color: var(--cd-text)!important; letter-spacing: -.035em;}
h1 {font-size: clamp(2.55rem, 6vw, 5.4rem)!important; line-height: .98!important; font-weight: 760!important;}
h2 {font-size: clamp(1.65rem, 3vw, 2.35rem)!important;}
label, [data-testid="stWidgetLabel"] p {font-size: .9rem!important; font-weight: 650!important; color: #dce5ec!important;}
[data-testid="stCaptionContainer"] p, .stCaption {font-size: .875rem!important; color: var(--cd-muted)!important;}
[data-testid="stSidebar"] {
  background: rgba(10, 13, 19, .96);
  border-right: 1px solid var(--cd-line);
}
[data-testid="stSidebarContent"] {padding-top: 1.5rem;}
[data-testid="stSidebar"] hr {border-color: var(--cd-line);}
[data-testid="stImage"] img {
  border-radius: 16px;
  border: 1px solid var(--cd-line);
  box-shadow: 0 22px 55px rgba(0,0,0,.34);
}
[data-testid="stFileUploaderDropzone"], [data-testid="stCameraInput"] {
  background: var(--cd-panel);
  border: 1px solid var(--cd-line);
  border-radius: 16px;
}
[data-testid="stAlert"] {border-radius: 14px; border: 1px solid var(--cd-line);}
[data-testid="stMetric"] {
  background: var(--cd-panel);
  border: 1px solid var(--cd-line);
  border-radius: 14px;
  padding: .85rem 1rem;
}
.stButton > button, .stDownloadButton > button {
  min-height: 2.8rem;
  border-radius: 12px;
  border: 1px solid rgba(160,183,204,.25);
  font-size: .92rem;
  font-weight: 700;
  transition: transform .16s ease, border-color .16s ease, box-shadow .16s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  transform: translateY(-1px);
  border-color: var(--cd-cyan);
  box-shadow: 0 8px 24px rgba(85,245,211,.12);
}
.stButton > button[kind="primary"] {
  background: var(--cd-cyan);
  color: #04100d;
  border-color: var(--cd-cyan);
}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible,
input:focus-visible, [role="radio"]:focus-visible, [role="slider"]:focus-visible {
  outline: 3px solid rgba(184,255,102,.8)!important;
  outline-offset: 3px!important;
}
[data-testid="stTextInput"] input {
  background: rgba(255,255,255,.045);
  border: 1px solid var(--cd-line);
  border-radius: 11px;
  color: var(--cd-text);
}
/* Explicit pairs prevent light browser themes from mixing with our dark UI. */
.stApp button[kind="secondary"],
.stApp button[kind="tertiary"],
[data-testid="stDownloadButton"] button,
[data-testid="stFileUploaderDropzone"] button {
  background: #1c2735!important;
  color: #f4f8fb!important;
  border-color: #718296!important;
}
.stApp button[kind="primary"] {
  background: #55f5d3!important;
  color: #04100d!important;
  border-color: #55f5d3!important;
}
.stApp button[kind] p, .stApp button[kind] span,
[data-testid="stDownloadButton"] button p {
  color: inherit!important;
}
.stApp button[kind]:hover:not(:disabled) {
  background: #314359!important;
  color: #ffffff!important;
}
.stApp button[kind="primary"]:hover:not(:disabled) {
  background: #91ffe5!important;
  color: #04100d!important;
}
.stApp button[kind]:disabled,
[data-testid="stDownloadButton"] button:disabled {
  background: #27313e!important;
  color: #bdc8d5!important;
  border-color: #536276!important;
  opacity: 1!important;
  box-shadow: none!important;
  transform: none!important;
}
.stApp button:focus-visible {
  outline: 3px solid #b8ff66!important;
  outline-offset: 3px!important;
}
[data-testid="stProgress"] > div > div {background: var(--cd-cyan);}
.cd-brand {padding: .35rem 0 1rem;}
.cd-brand-mark {font-size: 1.35rem; color: var(--cd-cyan); font-weight: 800; letter-spacing: -.04em;}
.cd-brand-sub {font-size: .875rem; color: var(--cd-muted); letter-spacing: .12em; text-transform: uppercase; margin-top: .2rem;}
.cd-hero {padding: 1.7rem 0 1.45rem; max-width: 970px;}
.cd-kicker {font-size: .875rem; line-height: 1.2; font-weight: 800; letter-spacing: .18em; text-transform: uppercase; color: var(--cd-cyan); margin-bottom: .8rem;}
.cd-hero h1 {margin: 0 0 1rem; max-width: 920px;}
.cd-hero p {font-size: clamp(1rem, 2vw, 1.18rem); color: #aeb9c4; max-width: 760px; margin: 0;}
.cd-section {margin: .35rem 0 1.3rem;}
.cd-section h2 {margin: .12rem 0 .55rem;}
.cd-section p {color: var(--cd-muted); max-width: 760px; margin: 0;}
.cd-step {font-size: .875rem; font-weight: 800; letter-spacing: .13em; text-transform: uppercase; color: var(--cd-lime); margin: 1.4rem 0 .5rem;}
.cd-status-grid {display: grid; grid-template-columns: repeat(auto-fit,minmax(130px,1fr)); gap: .55rem; margin: .7rem 0 1.15rem;}
.cd-status {background: var(--cd-panel); border: 1px solid var(--cd-line); border-radius: 13px; padding: .72rem .8rem; min-width: 0;}
.cd-status-label {display:block; color: #82909e; font-size: .875rem; font-weight: 800; letter-spacing: .11em; text-transform: uppercase; margin-bottom: .22rem;}
.cd-status-value {display:block; color: var(--cd-text); font-size: .9rem; font-weight: 720; overflow-wrap:anywhere;}
.cd-pill {display:inline-flex; align-items:center; border:1px solid rgba(85,245,211,.32); background:rgba(85,245,211,.08); color:var(--cd-cyan); border-radius:999px; padding:.32rem .68rem; font-size:.875rem; font-weight:760; margin:.1rem 0 .55rem;}
.cd-pill.violet {border-color:rgba(167,139,250,.38);background:rgba(167,139,250,.09);color:#c4b5fd;}
.cd-option {font-size:.875rem;font-weight:800;letter-spacing:.12em;text-transform:uppercase;color:var(--cd-muted);margin-bottom:.45rem;}
.cd-sidebar-card {background:var(--cd-panel);border:1px solid var(--cd-line);border-radius:14px;padding:.85rem;margin:.85rem 0;}
.cd-sidebar-card strong {font-size:.875rem;color:var(--cd-text);}
.cd-sidebar-row {display:flex;justify-content:space-between;gap:.5rem;font-size:.875rem;color:var(--cd-muted);margin-top:.45rem;}
.cd-sidebar-row b {color:var(--cd-cyan);font-weight:760;}
@media (max-width: 760px) {
  .block-container {padding: 1.25rem 1rem 3rem;}
  .cd-hero {padding-top: .8rem;}
  div[data-testid="stHorizontalBlock"] {flex-direction: column; gap: 1rem;}
  div[data-testid="column"] {width: 100%!important; flex: 1 1 100%!important;}
  .cd-status-grid {grid-template-columns: repeat(2,minmax(0,1fr));}
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {scroll-behavior:auto!important;transition:none!important;animation:none!important;}
}
</style>
"""


def inject_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(kicker, title, body):
    st.markdown(
        f'<section class="cd-hero"><div class="cd-kicker">{escape(kicker)}</div>'
        f'<h1>{escape(title)}</h1><p>{escape(body)}</p></section>',
        unsafe_allow_html=True,
    )


def section(kicker, title, body):
    st.markdown(
        f'<section class="cd-section"><div class="cd-kicker">{escape(kicker)}</div>'
        f'<h2>{escape(title)}</h2><p>{escape(body)}</p></section>',
        unsafe_allow_html=True,
    )


def step(text):
    st.markdown(f'<div class="cd-step">{escape(text)}</div>', unsafe_allow_html=True)


def pill(text, tone="cyan"):
    css_class='cd-pill violet' if tone=='violet' else 'cd-pill'
    st.markdown(f'<div class="{css_class}">{escape(text)}</div>', unsafe_allow_html=True)


def status_grid(items):
    cells=''.join(
        '<div class="cd-status">'
        f'<span class="cd-status-label">{escape(str(label))}</span>'
        f'<span class="cd-status-value">{escape(str(value))}</span></div>'
        for label,value in items
    )
    st.markdown(f'<div class="cd-status-grid">{cells}</div>', unsafe_allow_html=True)


def option_label(text):
    st.markdown(f'<div class="cd-option">{escape(text)}</div>', unsafe_allow_html=True)


def _is_personal_profile(model):
    """Match the ranking-adapter contract used by recommendation services.

    Part B marks an intentional generic/low-data model with
    ``is_personalized=False``. The built-in mock adapter and supported custom
    adapters predate that optional field, so a saved model without it remains
    a usable personal profile.
    """
    return isinstance(model,dict) and model.get('is_personalized') is not False


def profile_readiness(ranker, user, task, decisive):
    """Return profile state only when a current usable model is available."""
    try:
        model=ranker.load_model(user,task)
    except Exception:
        return {'label':'Update needed','model':None,'load_error':True}
    personalized=_is_personal_profile(model)
    if personalized and model.get('choice_count')==decisive:
        label='Ready'
    elif personalized:
        label='Update needed'
    elif decisive>=6:
        label='Ready to save'
    else:
        label='Learning'
    return {'label':label,'model':model if personalized else None,'load_error':False}


def sidebar_readiness(composition_state, color_state):
    st.markdown(
        '<div class="cd-sidebar-card"><strong>Profile readiness</strong>'
        f'<div class="cd-sidebar-row"><span>Framing</span><b>{escape(composition_state)}</b></div>'
        f'<div class="cd-sidebar-row"><span>Color</span><b>{escape(color_state)}</b></div></div>',
        unsafe_allow_html=True,
    )
