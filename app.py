"""Insurance Support Assistant — Chat-Bubble Conversation with Standard Action Buttons."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st

from src.config import Settings, get_settings
from src.database import ensure_database
from src.workflow import ConversationSession, InsuranceSupportWorkflow, WorkflowResult

OPENING_ASSISTANT_MESSAGE = (
    "Hi! I can help you check billing balances and payment history, review auto policy "
    "coverage, track an open claim, or answer general coverage questions. Select a "
    "suggested question below or type your own."
)

FOLLOWUP_CLOSING_LINE = (
    "Do you have any other questions? You can pick another topic below or type your question."
)

DEFAULT_CLOSING_LINE = "Please let me know if there is anything else I can help you with!"

STARTER_PROMPTS: List[str] = [
    "Show overdue balance and payment history for POL000001",
    "Check coverage limits and deductibles for policy POL000002",
    "What is the current status of claim CLM000001?",
    "What is the difference between collision and comprehensive coverage?",
]

_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_BACKTICK_RE = re.compile(r"`([^`]+)`")

ASSISTANT_AVATAR_SVG = (
    "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' "
    "stroke='#FFFFFF' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/>"
    "<path d='m9 12 2 2 4-4'/>"
    "</svg>"
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg: #FFFFFF;
    --sidebar-bg: #F8FAFC;
    --border: #E2E8F0;
    --border-btn: #CBD5E1;
    --navy: #0F172A;
    --slate: #475569;
    --teal: #0F766E;
    --assistant-bubble: #F1F5F9;
    --green-bg: #ECFDF5;
    --green-text: #15803D;
    --green-border: #BBF7D0;
}

/* Hide Deploy button, footer, menu, and heading anchors WITHOUT hiding the sidebar toggle */
#MainMenu,
footer,
.stDeployButton,
[data-testid="stAppDeployButton"],
[data-testid="stStatusWidget"],
[data-testid="stDecoration"],
a.header-anchor,
[data-testid="stHeaderActionElements"] {
    display: none !important;
    visibility: hidden !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}

/* Base typography & canvas */
html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: var(--bg) !important;
    color: var(--navy) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    font-size: 14px !important;
}

/* Locked 820px centered geometry */
[data-testid="stAppViewContainer"] .main .block-container,
[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 820px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 1.5rem 1.5rem 6rem 1.5rem !important;
}

/* ==================================================================
   Minimal Left Sidebar (Only Dark + New Chat Button)
   ================================================================== */
section[data-testid="stSidebar"] {
    background-color: var(--sidebar-bg) !important;
    border-right: 1px solid var(--border) !important;
    width: 240px !important;
    min-width: 240px !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
    padding: 0.5rem 0.75rem 0 0.75rem !important;
    min-height: 2rem !important;
    height: auto !important;
    margin-bottom: 0 !important;
}

[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding: 1.25rem 0.95rem 0.75rem 0.95rem !important;
}

section[data-testid="stSidebar"] .stButton > button[kind="primary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    border-radius: 8px !important;
    background-color: var(--navy) !important;
    border: 1px solid var(--navy) !important;
    color: #FFFFFF !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
    padding: 0.46rem 0.85rem !important;
    min-height: 2.25rem !important;
    justify-content: center !important;
    align-items: center !important;
}

section[data-testid="stSidebar"] .stButton > button[kind="primary"] p,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover {
    background-color: var(--teal) !important;
    border-color: var(--teal) !important;
}

/* ==================================================================
   Flush-Left Main Header Bar (Consistent in All States)
   ================================================================== */
.header-brand-row {
    display: flex;
    align-items: center;
    justify-content: flex-start;
    gap: 10px;
    width: 100%;
    margin: 0 0 1.25rem 0;
}

.header-brand-title {
    font-size: 18px;
    font-weight: 700;
    color: var(--navy);
    letter-spacing: -0.02em;
    line-height: 1.2;
}

.ready-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.34rem;
    font-size: 12px;
    font-weight: 600;
    color: var(--green-text);
    background: var(--green-bg);
    border: 1px solid var(--green-border);
    padding: 0.16rem 0.6rem;
    border-radius: 999px;
    line-height: 1.2;
}

.ready-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #16A34A;
    display: inline-block;
}

/* ==================================================================
   Chat Bubbles — Strictly for User & Assistant Conversation Messages
   ================================================================== */
.chat-thread {
    display: flex;
    flex-direction: column;
    gap: 0.9rem;
    margin: 0.1rem 0 1rem 0;
}

.msg-row-user {
    display: flex;
    justify-content: flex-end;
    width: 100%;
}

.bubble-user {
    background-color: #0F172A;
    color: #FFFFFF;
    max-width: 72%;
    padding: 12px 16px;
    border-radius: 18px 18px 4px 18px;
    font-size: 14.5px;
    line-height: 1.5;
    font-weight: 400;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.14);
    word-wrap: break-word;
}

.msg-row-assistant {
    display: flex;
    align-items: flex-start;
    gap: 0.65rem;
    width: 100%;
}

.assistant-avatar {
    width: 30px;
    height: 30px;
    min-width: 30px;
    border-radius: 50%;
    background: linear-gradient(135deg, #0F172A 0%, #0F766E 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-top: 2px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.16);
}

.bubble-assistant {
    background-color: var(--assistant-bubble);
    border: 1px solid var(--border);
    color: var(--navy);
    max-width: 82%;
    padding: 14px 18px;
    border-radius: 18px 18px 18px 4px;
    font-size: 14.5px;
    line-height: 1.58;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    word-wrap: break-word;
}

.bubble-assistant p {
    margin: 0 0 0.55rem 0;
    color: var(--navy);
    font-size: 14.5px;
    line-height: 1.58;
}

.bubble-assistant p:last-child {
    margin-bottom: 0;
}

.bubble-assistant ul {
    margin: 0.25rem 0 0.6rem 1.15rem;
    padding: 0;
}

.bubble-assistant ul:last-child {
    margin-bottom: 0;
}

.bubble-assistant li {
    margin-bottom: 0.28rem;
    color: var(--navy);
    font-size: 14.5px;
    line-height: 1.55;
}

.bubble-assistant strong {
    color: var(--navy);
    font-weight: 600;
}

/* ==================================================================
   Standard Rectangular Left-Aligned Suggested Question Buttons
   ================================================================== */
[data-testid="stMain"] .stButton > button[kind="secondary"],
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"] {
    border-radius: 8px !important;
    border: 1px solid var(--border-btn) !important;
    background-color: #FFFFFF !important;
    color: var(--navy) !important;
    padding: 0.48rem 0.85rem !important;
    min-height: 2.35rem !important;
    height: auto !important;
    justify-content: flex-start !important;
    text-align: left !important;
    box-shadow: none !important;
    transition: background-color 0.15s ease, border-color 0.15s ease !important;
}

[data-testid="stMain"] .stButton > button[kind="secondary"] p,
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"] p {
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: var(--navy) !important;
    text-align: left !important;
    line-height: 1.4 !important;
    margin: 0 !important;
}

[data-testid="stMain"] .stButton > button[kind="secondary"]:hover,
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover {
    background-color: #F8FAFC !important;
    border-color: var(--navy) !important;
}

/* ==================================================================
   Docked Bottom Chat Input (Flush 820px Alignment)
   ================================================================== */
[data-testid="stBottom"] {
    background: linear-gradient(180deg, rgba(255, 255, 255, 0) 0%, #FFFFFF 30%) !important;
    padding-top: 0.55rem !important;
    padding-bottom: 0.85rem !important;
}

[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
    max-width: 820px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

[data-testid="stChatInput"] {
    border-radius: 14px !important;
    border: 1px solid #CBD5E1 !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.06) !important;
}

[data-testid="stChatInput"] textarea {
    font-size: 14.5px !important;
    color: var(--navy) !important;
}
</style>
"""


def _format_inline(text: str) -> str:
    """Escape HTML and format clean bold/italic markdown while stripping backticks."""
    cleaned = _BACKTICK_RE.sub(r"\1", text)
    escaped = html.escape(cleaned)
    escaped = _BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    escaped = _ITALIC_RE.sub(r"<em>\1</em>", escaped)
    return escaped


def _markdown_to_bubble_html(text: str) -> str:
    """Convert structured assistant markdown into semantic HTML paragraphs and lists."""
    lines = (text or "").splitlines()
    parts: List[str] = []
    in_list = False
    para_lines: List[str] = []

    def flush_para() -> None:
        if para_lines:
            parts.append(f"<p>{'<br/>'.join(_format_inline(l) for l in para_lines)}</p>")
            para_lines.clear()

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            parts.append("</ul>")
            in_list = False

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            flush_para()
            close_list()
            continue

        if stripped.startswith("- ") or stripped.startswith("• "):
            flush_para()
            if not in_list:
                parts.append("<ul>")
                in_list = True
            parts.append(f"<li>{_format_inline(stripped[2:].strip())}</li>")
        else:
            close_list()
            para_lines.append(stripped)

    flush_para()
    close_list()
    return "".join(parts) or "<p></p>"


def _render_assistant_bubble(content: str) -> str:
    body_html = _markdown_to_bubble_html(content)
    return (
        f"<div class='msg-row-assistant'>"
        f"  <div class='assistant-avatar'>{ASSISTANT_AVATAR_SVG}</div>"
        f"  <div class='bubble-assistant'>{body_html}</div>"
        f"</div>"
    )


def _render_user_bubble(content: str) -> str:
    safe_user = html.escape(content).replace("\n", "<br/>")
    return (
        f"<div class='msg-row-user'>"
        f"  <div class='bubble-user'>{safe_user}</div>"
        f"</div>"
    )


def _append_guided_closing(content: str) -> str:
    """Replace generic closing with guided follow-up line (or append cleanly)."""
    text = (content or "").strip()
    if FOLLOWUP_CLOSING_LINE in text:
        return text
    if text.endswith(DEFAULT_CLOSING_LINE):
        trimmed = text[: -len(DEFAULT_CLOSING_LINE)].rstrip()
        return f"{trimmed}\n\n{FOLLOWUP_CLOSING_LINE}"
    return f"{text}\n\n{FOLLOWUP_CLOSING_LINE}"


def _render_chat_thread(
    messages: List[Dict[str, str]],
    has_remaining_prompts: bool,
    awaiting_clarification: bool = False,
) -> str:
    """Render persistent opening greeting followed by all conversation turns."""
    blocks: List[str] = [
        "<div class='chat-thread'>",
        _render_assistant_bubble(OPENING_ASSISTANT_MESSAGE),
    ]
    last_idx = len(messages) - 1
    for idx, msg in enumerate(messages):
        if msg["role"] == "user":
            blocks.append(_render_user_bubble(msg["content"]))
        else:
            content = msg["content"]
            if (
                idx == last_idx
                and has_remaining_prompts
                and not awaiting_clarification
            ):
                content = _append_guided_closing(content)
            blocks.append(_render_assistant_bubble(content))
    blocks.append("</div>")
    return "".join(blocks)


def _init_session_state() -> None:
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "workflow_session" not in st.session_state:
        st.session_state.workflow_session = ConversationSession()
    if "selected_prompts" not in st.session_state:
        st.session_state.selected_prompts = set()


def _reset_conversation() -> None:
    st.session_state.chat_messages = []
    st.session_state.workflow_session = ConversationSession()
    st.session_state.selected_prompts = set()


def _track_selected_prompt(user_text: str) -> None:
    """Record matching suggested prompt when clicked or typed verbatim."""
    normalized = user_text.strip().lower()
    for prompt in STARTER_PROMPTS:
        if prompt.strip().lower() == normalized:
            st.session_state.selected_prompts.add(prompt)
            break


def _get_remaining_prompts() -> List[str]:
    selected = st.session_state.get("selected_prompts", set())
    return [p for p in STARTER_PROMPTS if p not in selected]


@st.cache_resource(show_spinner=False)
def _get_workflow(
    use_live_openai: bool,
    api_key: Optional[str],
    model: str,
    db_path: str,
) -> InsuranceSupportWorkflow:
    base = get_settings()
    runtime_settings = Settings(
        openai_api_key=api_key,
        openai_model=model,
        insurance_db_path=Path(db_path),
        chroma_db_path=base.chroma_db_path,
        enable_chromadb=base.enable_chromadb,
        max_iterations=base.max_iterations,
    )
    return InsuranceSupportWorkflow(
        settings=runtime_settings,
        mode="openai" if use_live_openai else "offline",
        db_path=db_path,
    )


def _send_message(workflow: InsuranceSupportWorkflow, user_text: str) -> None:
    cleaned = user_text.strip()
    if not cleaned:
        return
    _track_selected_prompt(cleaned)
    st.session_state.chat_messages.append({"role": "user", "content": cleaned})
    result: WorkflowResult = workflow.run_turn(
        user_message=cleaned,
        session=st.session_state.workflow_session,
    )
    st.session_state.workflow_session = result.session
    st.session_state.chat_messages.append(
        {"role": "assistant", "content": result.final_response}
    )


def main() -> None:
    st.set_page_config(
        page_title="Insurance Support Assistant",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()

    settings = get_settings()
    ensure_database(settings.insurance_db_path)

    # ------------------------------------------------------------------
    # Minimal Left Sidebar (Only Dark + New Chat Button; Mode Auto-Detected)
    # ------------------------------------------------------------------
    with st.sidebar:
        if st.button(
            "+ New Chat",
            type="primary",
            use_container_width=True,
            key="sidebar_new_chat_btn",
        ):
            _reset_conversation()
            st.rerun()

    workflow = _get_workflow(
        use_live_openai=settings.has_openai_key,
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        db_path=str(settings.insurance_db_path),
    )

    # ------------------------------------------------------------------
    # Flush-Left Main Header Bar
    # ------------------------------------------------------------------
    st.markdown(
        """
        <div class="header-brand-row">
            <span class="header-brand-title">Insurance Support Assistant</span>
            <span class="ready-pill"><span class="ready-dot"></span>Ready</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # Conversation Thread (Chat Bubbles Strictly for Messages Only)
    # ------------------------------------------------------------------
    remaining = _get_remaining_prompts()
    awaiting_clarification = bool(st.session_state.workflow_session.awaiting_clarification)

    st.markdown(
        _render_chat_thread(
            st.session_state.chat_messages,
            has_remaining_prompts=bool(remaining),
            awaiting_clarification=awaiting_clarification,
        ),
        unsafe_allow_html=True,
    )

    # Standard, left-aligned rectangular buttons for unselected suggested questions
    if remaining and not awaiting_clarification:
        for prompt in remaining:
            prompt_idx = STARTER_PROMPTS.index(prompt)
            if st.button(
                prompt,
                type="secondary",
                key=f"suggested_q_{prompt_idx}",
            ):
                _send_message(workflow, prompt)
                st.rerun()

    # ------------------------------------------------------------------
    # Docked Bottom Chat Input
    # ------------------------------------------------------------------
    user_message = st.chat_input("Ask about your policy, billing, or claim...")
    if user_message:
        _send_message(workflow, user_message)
        st.rerun()


if __name__ == "__main__":
    main()
