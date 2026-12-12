"""Streamlit UI for the multi-agent RAG chatbot (deployable on Streamlit Community Cloud).

Runs the backend pipeline in-process — no FastAPI server needed:
    Memory -> Planner -> RAG / Web -> Verifier -> Synthesizer

Configuration comes from backend/.env locally, or from Streamlit secrets on Streamlit Cloud
(see .streamlit/secrets.toml.example). Run locally with:  streamlit run streamlit_app.py
"""
import asyncio
import os
import queue
import re
import sys
import threading
import uuid
from pathlib import Path

import streamlit as st

# ---------------------------------------------------------------- setup
# Streamlit Cloud secrets -> environment variables, before the backend reads its settings.
try:
    for key, value in st.secrets.items():
        if isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(key.upper(), str(value))
except Exception:  # no secrets file locally: backend/.env is used instead
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent / "backend"))

from app import memory  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.pipeline import run_pipeline  # noqa: E402
from app.rag.loaders import SUPPORTED_EXTENSIONS, extract_text  # noqa: E402
from app.rag.models import reranker  # noqa: E402
from app.rag.store import get_store  # noqa: E402
from app.users import AuthError, create_account, login  # noqa: E402

settings = get_settings()
TITLE = "Research Assistant"
SUGGESTIONS = (
    ("Summarize my documents", "Summarize the key points of my uploaded documents"),
    ("Find a policy", "What does the refund policy say?"),
    ("Spot deadlines", "List any deadlines or dates mentioned in the files"),
    ("Explain a process", "Explain the main process described in my documents step by step"),
)

st.set_page_config(page_title=TITLE, page_icon="💬", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --ra-bg: #ffffff;
        --ra-sidebar: #f8f9fb;
        --ra-border: #e6e8ec;
        --ra-border-strong: #d3d7de;
        --ra-text: #0f172a;
        --ra-muted: #64748b;
        --ra-soft: #f1f3f6;
        --ra-primary: #2563eb;
        --ra-primary-soft: #eff4ff;
    }
    [data-testid="stAppViewContainer"] { background: var(--ra-bg); }
    [data-testid="stSidebar"] {
        background: var(--ra-sidebar);
        border-right: 1px solid var(--ra-border);
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.65rem;
    }
    [data-testid="stSidebar"] hr {
        border-color: var(--ra-border);
        margin: 0.75rem 0;
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 980px;
        padding-top: 1.25rem;
        padding-bottom: 5.5rem;
    }
    [data-testid="stChatInput"] {
        border-radius: 14px;
        box-shadow: 0 8px 28px rgba(15, 23, 42, 0.08);
    }
    [data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: 0.25rem 0.75rem;
    }
    [data-testid="stChatMessage"]:hover {
        background: #fafbfc;
    }
    .ra-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 0 0 0.6rem;
    }
    .ra-brand-mark {
        width: 34px;
        height: 34px;
        border-radius: 9px;
        display: grid;
        place-items: center;
        background: #0f172a;
        color: #ffffff;
        font-size: 16px;
    }
    .ra-brand-name {
        color: var(--ra-text);
        font-size: 15px;
        font-weight: 700;
        line-height: 1.2;
    }
    .ra-brand-sub {
        color: var(--ra-muted);
        font-size: 12px;
        margin-top: 2px;
    }
    .ra-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        min-height: 44px;
        margin-bottom: 0.25rem;
        border-bottom: 1px solid var(--ra-border);
        padding-bottom: 0.55rem;
    }
    .ra-topbar h1 {
        font-size: 21px;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .ra-status {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        color: #15803d;
        background: #effaf3;
        border: 1px solid #b7e4c7;
        border-radius: 999px;
        font-size: 12px;
        padding: 3px 9px;
    }
    .ra-status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #15803d;
    }
    .ra-welcome {
        max-width: 720px;
        margin: 12vh auto 0;
        text-align: center;
    }
    .ra-welcome h2 {
        margin: 0.8rem 0 0.35rem;
        font-size: 30px;
        letter-spacing: -0.035em;
    }
    .ra-welcome p {
        color: var(--ra-muted);
        margin: 0 auto 1.4rem;
        max-width: 560px;
    }
    .ra-section {
        color: var(--ra-muted);
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin: 0.85rem 0 0.4rem;
    }
    .ra-account {
        display: flex;
        align-items: center;
        gap: 9px;
        margin-top: 0.8rem;
        padding: 10px 8px 2px;
        border-top: 1px solid var(--ra-border);
    }
    .ra-avatar {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        display: grid;
        place-items: center;
        background: #0f172a;
        color: white;
        font-weight: 700;
        flex-shrink: 0;
    }
    .ra-account-text {
        min-width: 0;
        flex: 1;
    }
    .ra-account-email {
        display: block;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        color: var(--ra-text);
        font-size: 12.5px;
        font-weight: 600;
    }
    .ra-account-sub {
        color: var(--ra-muted);
        font-size: 11px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

STAGE_LABELS = {
    "memory": "Memory", "planner": "Planner agent", "rag": "RAG search", "web": "Web search",
    "verifier": "Verifier agent", "synthesizer": "Synthesizer agent",
}
STATUS_ICONS = {
    "done": "✅", "warning": "⚠️", "error": "❌", "blocked": "⛔", "skipped": "➖", "running": "⏳",
}


# ---------------------------------------------------------------- async bridge
@st.cache_resource
def event_loop() -> asyncio.AbstractEventLoop:
    """One long-lived event loop in a background thread: the async LLM / Supermemory clients and the
    background memory saves live on it across Streamlit reruns."""
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True, name="pipeline-loop").start()
    return loop


def iterate(agen):
    """Consume an async generator from Streamlit's (sync) script thread."""
    q: queue.Queue = queue.Queue()

    async def pump():
        try:
            async for event in agen:
                q.put(event)
        except Exception as exc:
            q.put({"type": "error", "message": str(exc)})
        finally:
            q.put(None)

    asyncio.run_coroutine_threadsafe(pump(), event_loop())
    while (event := q.get()) is not None:
        yield event


@st.cache_resource(show_spinner="Loading the search models (first start only)…")
def warm_up() -> bool:
    if settings.enable_rag:
        get_store()
        if settings.enable_reranker:
            reranker()
    return True


def strip_citations(text: str) -> str:
    text = re.sub(r"\s?【\d{1,3}(?:†[^】]*)?】", "", text)
    text = re.sub(r"\s?\[\d{1,3}\](?!\()", "", text)
    return re.sub(r" +([.,;:!?])", r"\1", text)


# ---------------------------------------------------------------- session state
ss = st.session_state
ss.setdefault("user", None)            # {"email", "user_id"} once logged in
ss.setdefault("messages", [])          # {"role", "content", "sources", "steps"}
ss.setdefault("conversation_id", uuid.uuid4().hex)
ss.setdefault("ingested", set())       # uploader file ids already indexed
ss.setdefault("sidebar_tab", "Documents")
ss.setdefault("web_search", False)
ss.setdefault("use_memory", True)


# ---------------------------------------------------------------- login / create account
def auth_screen() -> None:
    """Shown until someone logs in. Each account has a permanent user id, so its memory persists across visits."""
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        st.title(TITLE)
        st.caption("Log in or create an account. Your conversations are remembered only for your account.")
        tab_login, tab_signup = st.tabs(["Log in", "Create account"])
        with tab_login, st.form("login"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", type="primary", use_container_width=True):
                try:
                    ss.user = login(email, password)
                    st.rerun()
                except AuthError as exc:
                    st.error(str(exc))
        with tab_signup, st.form("signup"):
            email = st.text_input("Email")
            password = st.text_input("New password", type="password", help="At least 8 characters")
            confirm = st.text_input("Confirm password", type="password")
            if st.form_submit_button("Create account", type="primary", use_container_width=True):
                try:
                    if password != confirm:
                        raise AuthError("The passwords don't match.")
                    ss.user = create_account(email, password)
                    st.rerun()
                except AuthError as exc:
                    st.error(str(exc))


if not ss.user:
    auth_screen()
    st.stop()

warm_up()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(
        '<div class="ra-brand"><div class="ra-brand-mark">✦</div>'
        '<div><div class="ra-brand-name">Agentic RAG</div>'
        '<div class="ra-brand-sub">Multi-agent research</div></div></div>',
        unsafe_allow_html=True,
    )
    ss.sidebar_tab = st.radio(
        "Sidebar view",
        ("Documents", "Pipeline", "Settings"),
        horizontal=True,
        label_visibility="collapsed",
    )

    if ss.sidebar_tab == "Documents":
        st.markdown('<div class="ra-section">Knowledge base</div>', unsafe_allow_html=True)
        if settings.enable_rag:
            files = st.file_uploader(
                "Upload documents",
                type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
                accept_multiple_files=True,
                help="Upload PDFs, text, Markdown, CSV, JSON or HTML files.",
            )
            for f in files or []:
                if f.file_id in ss.ingested:
                    continue
                with st.status(f"Indexing {f.name}", expanded=True) as box:
                    def progress(stage, status, detail="", value=None, _box=box):
                        if status != "running":
                            _box.write(f"{STATUS_ICONS.get(status, '•')} **{stage.replace('_', ' ')}** · {detail}")
                    try:
                        text = extract_text(f.name, f.getvalue(), progress)
                        doc = get_store().add_document(text, f.name, progress)
                        box.update(label=f"{f.name}: {doc['chunks']} chunks indexed", state="complete", expanded=False)
                        ss.ingested.add(f.file_id)
                    except Exception as exc:
                        box.update(label=f"{f.name}: {exc}", state="error")

            documents = get_store().list_documents()
            if documents:
                st.markdown('<div class="ra-section">Indexed documents</div>', unsafe_allow_html=True)
                for doc in documents:
                    c1, c2 = st.columns([5, 1])
                    c1.caption(f"📄 {doc['filename']}\n\n{doc['chunks']} chunks")
                    if c2.button("🗑", key=f"del-{doc['doc_id']}", help="Delete this document"):
                        get_store().delete_document(doc["doc_id"])
                        st.rerun()
            else:
                st.caption("No documents indexed yet.")
        else:
            st.info("RAG is disabled in the backend configuration.")

    elif ss.sidebar_tab == "Pipeline":
        st.markdown('<div class="ra-section">Latest run</div>', unsafe_allow_html=True)
        assistants = [m for m in ss.messages if m["role"] == "assistant"]
        if assistants:
            latest = assistants[-1]
            st.caption("**Question**")
            previous_user = next(
                (m["content"] for m in reversed(ss.messages) if m["role"] == "user"),
                "No question",
            )
            st.write(previous_user)
            if latest.get("steps"):
                for line in latest["steps"]:
                    st.markdown(line)
            else:
                st.caption("The pipeline details will appear after the next run.")
        else:
            st.caption("Send a question to inspect the agent pipeline.")

    else:
        st.markdown('<div class="ra-section">Chat settings</div>', unsafe_allow_html=True)
        memory_on = st.toggle(
            "🔖 Long-term memory",
            value=ss.use_memory,
            disabled=not settings.memory_available,
            help="Recall and save facts for this account.",
        )
        web_on = st.toggle(
            "🌐 Web search",
            value=ss.web_search,
            disabled=not settings.web_search_available,
            help="Search the web instead of your documents.",
        )
        ss.web_search = web_on
        ss.use_memory = memory_on

        st.markdown('<div class="ra-section">Models</div>', unsafe_allow_html=True)
        for agent_name in ("planner", "verifier", "synthesizer"):
            model_name = " · ".join(settings.agent_llm(agent_name))
            st.caption(f"**{agent_name.title()}**: {model_name}")

    st.markdown(
        f'<div class="ra-account"><div class="ra-avatar">{ss.user["email"][0].upper()}</div>'
        f'<div class="ra-account-text"><span class="ra-account-email">{ss.user["email"]}</span>'
        '<span class="ra-account-sub">Signed in</span></div></div>',
        unsafe_allow_html=True,
    )
    if st.button("Log out", use_container_width=True):
        for key in ("user", "messages", "conversation_id", "pending", "ingested", "sidebar_tab", "web_search", "use_memory"):
            ss.pop(key, None)
        st.rerun()


# ---------------------------------------------------------------- chat
def show_details(sources: list[dict], steps: list[str], verification: dict | None = None) -> None:
    if steps:
        with st.expander("Pipeline"):
            st.markdown("  \n".join(steps))
    if verification:
        with st.expander("Verification"):
            st.caption(verification.get("reasoning") or "Verification completed")
            if verification.get("verdict"):
                st.caption(f"Verdict: {verification['verdict']}")
            if verification.get("relevant_sources") is not None:
                st.caption(f"Relevant sources: {len(verification['relevant_sources'])}")
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for s in sources:
                link = f" — [{s['url']}]({s['url']})" if s.get("url") else ""
                st.markdown(f"**{s['title']}**{link}")
                st.caption(s["content"][:400] + ("…" if len(s["content"]) > 400 else ""))


top_left, top_right = st.columns([5, 1])
with top_left:
    st.markdown(
        '<div class="ra-topbar"><h1>Research Assistant</h1>'
        '<span class="ra-status"><span class="ra-status-dot"></span>Connected</span></div>',
        unsafe_allow_html=True,
    )
with top_right:
    if st.button("＋ New chat", use_container_width=True, disabled=not ss.messages):
        ss.messages, ss.conversation_id = [], uuid.uuid4().hex
        ss.sidebar_tab = "Documents"
        st.rerun()

# Read the input first so the welcome screen disappears as soon as the first question is sent.
prompt = st.chat_input("Ask anything…")
prompt = prompt or ss.pop("pending", None)

if not ss.messages and not prompt:
    st.markdown(
        '<div class="ra-welcome"><div style="font-size:24px">✦</div>'
        '<h2>How can I help you today?</h2>'
        '<p>Ask about your documents, or turn on Web search for up-to-date answers from the internet.</p></div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    for i, (title, suggestion) in enumerate(SUGGESTIONS):
        if cols[i % 2].button(f"{title}\n\n{suggestion}", use_container_width=True):
            ss.pending = suggestion
            st.rerun()

for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_details(m.get("sources", []), m.get("steps", []), m.get("verification"))

if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages][-20:]
    ss.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status = st.status("Thinking…", expanded=False)
        answer_box = st.empty()
        answer, sources, steps = "", [], []
        verification = None
        agen = run_pipeline(
            prompt,
            history,
            ss.web_search,
            ss.user["user_id"],
            ss.conversation_id,
            ss.use_memory,
        )
        for event in iterate(agen):
            kind = event["type"]
            if kind == "stage":
                label = STAGE_LABELS.get(event["stage"], event["stage"])
                if event["status"] == "running":
                    status.update(label=f"{label}: {event['detail']}")
                else:
                    line = f"{STATUS_ICONS.get(event['status'], '•')} **{label}** · {event['detail'] or event['status']}"
                    steps.append(line)
                    status.write(line)
            elif kind == "sources":
                sources = event["sources"]
            elif kind == "verification":
                verification = event["result"]
            elif kind == "token":
                answer += event["content"]
                answer_box.markdown(strip_citations(answer) + "▌")
            elif kind == "done":
                answer = event["answer"]
            elif kind == "error":
                answer = answer or f"Something went wrong: {event['message']}"
                steps.append(f"❌ **Error** · {event['message']}")
        answer = strip_citations(answer)
        answer_box.markdown(answer)
        status.update(label="Done", state="complete")
        show_details(sources, steps, verification)

    ss.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "steps": steps,
        "verification": verification,
    })
