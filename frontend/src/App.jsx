import { useCallback, useEffect, useRef, useState } from "react";
import {
  deleteDocument,
  getConfig,
  getMe,
  listDocuments,
  logOut,
  newId,
  setUnauthorizedHandler,
  streamChat,
  uploadDocumentStream,
} from "./api.js";
import { applyEvent, finishRun, newRun } from "./pipeline.js";
import { applyIngestEvent, failIngestJob, newIngestJob } from "./ingest.js";
import Sidebar from "./components/Sidebar.jsx";
import ChatMessage from "./components/ChatMessage.jsx";
import Composer from "./components/Composer.jsx";
import Icon from "./components/Icons.jsx";
import LoginScreen from "./components/LoginScreen.jsx";

const SUGGESTIONS = [
  { icon: "file", title: "Summarize my documents", text: "Summarize the key points of my uploaded documents" },
  { icon: "search", title: "Find a policy", text: "What does the refund policy say?" },
  { icon: "clock", title: "Spot deadlines", text: "List any deadlines or dates mentioned in the files" },
  { icon: "layers", title: "Explain a process", text: "Explain the main process described in my documents step by step" },
];

const MEMORY_KEY = "chatbot.useMemory";

/** The "use long-term memory" preference, remembered in this browser. */
function useMemoryPreference() {
  const [on, setOn] = useState(() => {
    try {
      return localStorage.getItem(MEMORY_KEY) !== "false";
    } catch {
      return true;
    }
  });
  const update = (value) => {
    setOn(value);
    try {
      localStorage.setItem(MEMORY_KEY, String(value));
    } catch {
      /* storage blocked: the setting lasts for this page load */
    }
  };
  return [on, update];
}

export default function App() {
  const [config, setConfig] = useState(null);
  const [auth, setAuth] = useState({ status: "checking", user: null }); // checking | anon | authed

  useEffect(() => {
    getConfig().then(setConfig).catch(() => setConfig({ error: true }));
    // A 401 from any API call (session expired or logged out elsewhere) returns to the login screen.
    setUnauthorizedHandler(() => setAuth({ status: "anon", user: null }));
  }, []);

  useEffect(() => {
    if (!config) return;
    if (config.error || config.auth === false) {
      setAuth({ status: "authed", user: null }); // offline (workspace shows it) or login disabled
      return;
    }
    getMe().then((user) => setAuth(user ? { status: "authed", user } : { status: "anon", user: null }));
  }, [config]);

  const logout = async () => {
    await logOut().catch(() => {}); // even if the server is unreachable, forget the session locally
    setAuth({ status: "anon", user: null });
  };

  if (!config || auth.status === "checking") {
    return <div className="boot"><span className="spinner" /></div>;
  }
  if (auth.status === "anon") {
    return <LoginScreen onLoggedIn={(user) => setAuth({ status: "authed", user })} />;
  }
  // key: a fresh workspace per account, so one user's chat never shows for the next.
  return <Workspace key={auth.user?.email || "guest"} config={config} user={auth.user} onLogout={logout} />;
}

function Workspace({ config, user, onLogout }) {
  const [messages, setMessages] = useState([]);
  const [busy, setBusy] = useState(false);
  const [tab, setTab] = useState("documents");
  const [selectedRun, setSelectedRun] = useState(null); // index of the assistant message shown in the Pipeline tab
  const [conversationId, setConversationId] = useState(newId); // groups this chat's turns in long-term memory
  const docs = useDocuments(config);
  const [memoryOn, setMemoryOn] = useMemoryPreference();
  const abortRef = useRef(null);
  const scrollRef = useRef(null);

  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages]);

  const updateMessage = (index, fn) =>
    setMessages((msgs) => msgs.map((m, i) => (i === index ? fn(m) : m)));

  const send = async (text, webSearch) => {
    const useMemory = memoryOn && !!config?.memory;
    if (!text.trim() || busy) return;
    const history = messages
      .filter((m) => m.content && !m.error)
      .map((m) => ({ role: m.role, content: m.content }));
    const index = messages.length + 1;

    setMessages((msgs) => [
      ...msgs,
      { role: "user", content: text },
      { role: "assistant", content: "", sources: [], verification: null, run: newRun(text, webSearch), done: false },
    ]);
    setSelectedRun(index);
    setTab("pipeline");
    setBusy(true);

    const onEvent = (evt) =>
      updateMessage(index, (m) => {
        const next = { ...m, run: applyEvent(m.run, evt) };
        if (evt.type === "sources") next.sources = evt.sources;
        if (evt.type === "verification") next.verification = evt.result;
        if (evt.type === "token") next.content = m.content + evt.content;
        if (evt.type === "done") Object.assign(next, { done: true, blocked: !!evt.blocked });
        if (evt.type === "error") Object.assign(next, { done: true, error: evt.message });
        return next;
      });

    abortRef.current = new AbortController();
    try {
      await streamChat({ message: text, history, webSearch, useMemory, conversationId }, onEvent, abortRef.current.signal);
    } catch (e) {
      const stopped = e.name === "AbortError";
      updateMessage(index, (m) => ({ ...m, error: stopped ? null : e.message, stopped, done: true }));
      updateMessage(index, (m) => ({ ...m, run: finishRun(m.run, stopped ? "stopped" : "error") }));
    } finally {
      updateMessage(index, (m) => ({ ...m, done: true, run: finishRun(m.run, "answered") }));
      setBusy(false);
    }
  };

  const newChat = () => {
    abortRef.current?.abort();
    setMessages([]);
    setSelectedRun(null);
    setConversationId(newId());
  };

  const showPipeline = (index) => {
    setSelectedRun(index);
    setTab("pipeline");
  };

  const run = selectedRun != null ? messages[selectedRun]?.run : null;

  return (
    <div className="app">
      <Sidebar
        tab={tab}
        onTab={setTab}
        config={config}
        docs={docs}
        run={run}
        busy={busy}
        memoryOn={memoryOn}
        onMemoryChange={setMemoryOn}
        user={user}
        onLogout={() => {
          abortRef.current?.abort();
          onLogout();
        }}
      />

      <main className="main">
        <header className="topbar">
          <div className="topbar-title">
            <h1>Research Assistant</h1>
            <ConnectionStatus config={config} />
          </div>
          <button className="btn btn-ghost" onClick={newChat} disabled={messages.length === 0}>
            <Icon name="plus" size={15} /> New chat
          </button>
        </header>

        <div className="thread" ref={scrollRef}>
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-mark"><Icon name="sparkles" size={20} /></div>
              <h2>How can I help you today?</h2>
              <p>Ask about your documents, or turn on Web search for up-to-date answers from the internet.</p>
              <div className="suggestions">
                {SUGGESTIONS.map((s) => (
                  <button key={s.title} className="suggestion" onClick={() => send(s.text, false)}>
                    <span className="suggestion-icon"><Icon name={s.icon} size={15} /></span>
                    <span className="suggestion-text">
                      <strong>{s.title}</strong>
                      <span>{s.text}</span>
                    </span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="thread-inner">
              {messages.map((m, i) => (
                <ChatMessage
                  key={i}
                  message={m}
                  onShowPipeline={() => showPipeline(i)}
                />
              ))}
            </div>
          )}
        </div>

        <Composer
          busy={busy}
          onSend={send}
          onStop={() => abortRef.current?.abort()}
          webAvailable={!!config?.web_search}
        />
      </main>
    </div>
  );
}

function ConnectionStatus({ config }) {
  if (!config) return <span className="status"><span className="dot" /> Connecting…</span>;
  if (config.error) return <span className="status bad"><span className="dot" /> Backend offline</span>;
  if (!config.groq_configured) return <span className="status warn"><span className="dot" /> GROQ_API_KEY missing</span>;
  return <span className="status good"><span className="dot" /> Connected</span>;
}

function useDocuments(config) {
  const [items, setItems] = useState([]);
  const [queue, setQueue] = useState([]); // live ingestion jobs, see ingest.js
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      setItems(await listDocuments());
      setError("");
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (config?.rag) refresh();
  }, [config?.rag, refresh]);

  // Uploads files one by one, streaming each ingestion step into the queue so the UI can show it live.
  const upload = async (files) => {
    const jobs = [...files].map((file) => ({ file, job: newIngestJob(file) }));
    setQueue((q) => [...jobs.map(({ job }) => job), ...q]);
    for (const { file, job } of jobs) {
      const update = (fn) => setQueue((q) => q.map((j) => (j.id === job.id ? fn(j) : j)));
      try {
        await uploadDocumentStream(file, (evt) => update((j) => applyIngestEvent(j, evt)));
      } catch (e) {
        update((j) => failIngestJob(j, e.message));
      }
      refresh(); // show the new document in the library right away
    }
  };

  const remove = async (id) => {
    try {
      await deleteDocument(id);
    } catch (e) {
      setError(e.message);
    }
    refresh();
  };

  const dismiss = (id) => setQueue((q) => q.filter((j) => j.id !== id));

  return { items, queue, loading, error, refresh, upload, remove, dismiss };
}
