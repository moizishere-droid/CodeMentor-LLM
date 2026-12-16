"""Presentation helpers shared by the workspace and request log views."""

from html import escape
import re
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ASSETS = Path(__file__).parent
_header = components.declare_component("codementor_header", path=str(ASSETS))
_session = components.declare_component("codementor_session", path=str(ASSETS / "session"))

def browser_session(**kwargs):
    return _session(**kwargs, key="browser_session", default=None)


def render_shell(*, show_navigation: bool = True) -> str:
    """Render navigation and apply the selected appearance."""
    st.session_state.setdefault("page", "workspace")
    st.session_state.setdefault("appearance", "light")
    if show_navigation:
        if "prompt" in st.session_state:
            st.session_state.draft = st.session_state.prompt
        # Widget state is available before rendering. Consume it first so the header
        # and page can finish in one run, rather than interrupting their own render.
        event = st.session_state.get("main_navigation")
        if isinstance(event, dict) and event != st.session_state.get("last_header_event"):
            st.session_state.last_header_event = event
            if event.get("page") == "home":
                # Only the explicit New Chat action resets the current conversation.
                st.session_state.page = "workspace"
            elif event.get("page") in ("workspace", "logs", "logout"):
                st.session_state.page = event["page"]
            if event.get("appearance") in ("light", "dark"):
                st.session_state.appearance = event["appearance"]
        _header(
            page=st.session_state.page,
            appearance=st.session_state.appearance,
            ack_revision=st.session_state.get("last_header_event", {}).get("revision", 0),
            key="main_navigation",
            default=None,
        )

    tokens = (ASSETS / "tokens.css").read_text(encoding="utf-8")
    styles = (ASSETS / "app.css").read_text(encoding="utf-8")
    st.markdown(
        f"<style>{tokens}\n:root {{color-scheme: {st.session_state.appearance};"
        f" --cm-appearance: {st.session_state.appearance};}}"
        f"\n{styles}</style>",
        unsafe_allow_html=True,
    )
    return str(st.session_state.page)


def render_heading(eyebrow: str, title: str, description: str, *, wide: bool = False) -> None:
    """Render escaped page copy."""
    st.markdown(
        f'<div class="cm-heading{" cm-heading-wide" if wide else ""}">'
        f'<span class="cm-eyebrow">{escape(eyebrow)}</span>'
        f"<h1>{escape(title)}</h1><p>{escape(description)}</p></div>",
        unsafe_allow_html=True,
    )

def format_answer_markdown(answer: str) -> str:
    """Preserve unfenced code in Markdown without mutating the stored model answer."""
    if not answer.strip() or "```" in answer or "~~~" in answer:
        return answer
    first=answer.lstrip().splitlines()[0]
    # Detect only strong code-prefix signals, including partial streamed Python
    # declarations. Do not wrap natural-language answers or existing code fences.
    python=re.match(r"^(?:async\s+def\s+\w+|def\s+\w+|class\s+\w+|from\s+[\w.]+\s+import\s+|import\s+[\w.]+)(?:[ (:.,]|$)",first)
    if python and (first.startswith(("def ","async def ","from ","import ")) or ":" in first):
        language="python"
    elif re.match(r"^(?:function\s+\w+\s*\(|(?:const|let|var)\s+\w+\s*=|class\s+\w+(?:\s+extends\s+\w+)?\s*\{)",first):
        language="javascript"
    elif re.match(r'^(?:#include\s+[<"]|using\s+namespace\s+)',first):
        language="cpp"
    elif re.match(r"^(?:public|private|protected)\s+(?:static\s+)?(?:class\s+\w+|[\w<>\[\]]+\s+\w+\s*\()",first):
        language="java"
    elif re.match(r"^<\?php(?:\s|$)",first):
        language="php"
    elif re.match(r"^(?:SELECT\s+|WITH\s+\w+\s+AS\s*\(|INSERT\s+INTO\s+|UPDATE\s+\w+\s+SET\s+|DELETE\s+FROM\s+)",first,re.IGNORECASE):
        language="sql"
    else:
        return answer
    return f"### Solution\n\n```{language}\n{answer.rstrip()}\n```"
