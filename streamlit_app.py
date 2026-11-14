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
from app.domains import active_domain  # noqa: E402
from app.pipeline import run_pipeline  # noqa: E402
from app.rag.loaders import SUPPORTED_EXTENSIONS, extract_text  # noqa: E402
from app.rag.models import reranker  # noqa: E402
from app.rag.store import get_store  # noqa: E402
from app.users import AuthError, create_account, login  # noqa: E402

settings = get_settings()
domain = active_domain()

st.set_page_config(page_title=domain.title, page_icon="🩺" if domain.key == "healthcare" else "💬", layout="wide")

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


# ---------------------------------------------------------------- login / create account
def auth_screen() -> None:
    """Shown until someone logs in. Each account has a permanent user id, so its memory persists across visits."""
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        st.title(domain.title)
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
    st.title(domain.title)
    st.caption("Multi-agent RAG · Planner → Verifier → Synthesizer")
    c1, c2 = st.columns([3, 2])
    c1.caption(f"👤 {ss.user['email']}")
    if c2.button("Log out", use_container_width=True):
        for key in ("user", "messages", "conversation_id", "pending"):
            ss.pop(key, None)
        st.rerun()

    web_on = st.toggle("🌐 Web search", value=False, disabled=not settings.web_search_available,
                       help="Search the web (Tavily) instead of your documents")
    memory_on = st.toggle("🔖 Memory", value=True, disabled=not settings.memory_available,
                          help="Recall what it knows about you and remember this chat (Supermemory)")

    if st.button("➕ New chat", use_container_width=True):
        ss.messages, ss.conversation_id = [], uuid.uuid4().hex
        st.rerun()

    if settings.enable_rag:
        st.divider()
        st.subheader("Documents")
        files = st.file_uploader(
            "Upload", type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
            accept_multiple_files=True, label_visibility="collapsed",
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
                except Exception as exc:
                    box.update(label=f"{f.name}: {exc}", state="error")
            ss.ingested.add(f.file_id)

        for doc in get_store().list_documents():
            c1, c2 = st.columns([5, 1])
            c1.caption(f"📄 {doc['filename']} · {doc['chunks']} chunks")
            if c2.button("🗑", key=f"del-{doc['doc_id']}", help="Delete this document"):
                get_store().delete_document(doc["doc_id"])
                st.rerun()

    st.divider()
    models = {a: " · ".join(settings.agent_llm(a)) for a in ("planner", "verifier", "synthesizer")}
    st.caption("  \n".join(f"**{a}**: {m}" for a, m in models.items()))
    if domain.restricted:
        st.caption(f"Answers {domain.name} questions only. General information, not professional advice."
                   if domain.key == "healthcare" else f"Answers {domain.name} questions only.")


# ---------------------------------------------------------------- chat
def show_details(sources: list[dict], steps: list[str]) -> None:
    if steps:
        with st.expander("Pipeline"):
            st.markdown("  \n".join(steps))
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for s in sources:
                link = f" — [{s['url']}]({s['url']})" if s.get("url") else ""
                st.markdown(f"**{s['title']}**{link}")
                st.caption(s["content"][:400] + ("…" if len(s["content"]) > 400 else ""))


# Read the input first so the welcome screen disappears as soon as the first question is sent.
prompt = st.chat_input(f"Ask a {domain.name} question…" if domain.restricted else "Ask a question…")
prompt = prompt or ss.pop("pending", None)

if not ss.messages and not prompt:
    st.header(f"Ask me a {domain.name} question" if domain.restricted else "What would you like to research?")
    cols = st.columns(2)
    for i, suggestion in enumerate(domain.suggestions):
        if cols[i % 2].button(suggestion, use_container_width=True):
            ss.pending = suggestion
            st.rerun()

for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_details(m.get("sources", []), m.get("steps", []))

if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages][-20:]
    ss.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status = st.status("Thinking…", expanded=False)
        answer_box = st.empty()
        answer, sources, steps = "", [], []
        agen = run_pipeline(prompt, history, web_on, ss.user["user_id"], ss.conversation_id, memory_on)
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
        show_details(sources, steps)

    ss.messages.append({"role": "assistant", "content": answer, "sources": sources, "steps": steps})
