import { useState } from "react";
import Icon from "./Icons.jsx";
import { forgetMemory, getMemory } from "../api.js";

const AGENT_LABELS = { planner: "Planner", verifier: "Verifier", synthesizer: "Synthesizer" };

export default function SettingsPanel({ config, memoryOn, onMemoryChange }) {
  if (!config) return <div className="muted small pad">Loading…</div>;
  if (config.error) {
    return (
      <div className="empty-note">
        <Icon name="alert" size={20} />
        <strong>Backend unreachable</strong>
        <span>Start the API on port 8000, then reload this page.</span>
      </div>
    );
  }

  const features = [
    ["Document search (RAG)", config.rag],
    ["Reranker", config.reranker],
    ["Web search", config.web_search],
    ["Verifier agent", config.verifier],
    ["Long-term memory", config.memory],
  ];

  return (
    <div className="panel settings">
      <section className="card">
        <h3 className="card-title">Chat preferences</h3>
        <SwitchRow
          label="Long-term memory"
          description={
            config.memory
              ? "Recall what the assistant knows about you and remember new chats."
              : "Unavailable: set ENABLE_MEMORY and SUPERMEMORY_API_KEY in backend/.env."
          }
          checked={memoryOn && config.memory}
          disabled={!config.memory}
          onChange={onMemoryChange}
        />
      </section>

      <section className="card">
        <h3 className="card-title">Status</h3>
        <StatusRow label="LLM provider" ok={config.groq_configured} text={config.groq_configured ? "Ready" : "GROQ_API_KEY missing"} />
        {features.map(([label, on]) => (
          <StatusRow key={label} label={label} ok={on} text={on ? "On" : "Off"} neutralOff />
        ))}
      </section>

      <section className="card">
        <h3 className="card-title">Models</h3>
        {Object.entries(config.models).map(([agent, value]) => {
          const [provider, model] = value.includes(" · ") ? value.split(" · ") : ["", value];
          return (
            <div className="model-row" key={agent}>
              <span className="model-role">{AGENT_LABELS[agent] || agent}</span>
              <span className="model-value">
                {provider && <span className={`provider ${provider}`}>{provider}</span>}
                <code title={model}>{model}</code>
              </span>
            </div>
          );
        })}
      </section>

      {config.memory && <MemoryCard />}

      <p className="settings-foot">
        <Icon name="sliders" size={12} /> Status and models come from <code>backend/.env</code>. Restart the API after
        changing it.
      </p>
    </div>
  );
}

function SwitchRow({ label, description, checked, disabled, onChange }) {
  return (
    <label className={`switch-row ${disabled ? "disabled" : ""}`}>
      <span className="switch-text">
        <strong>{label}</strong>
        <span>{description}</span>
      </span>
      <button
        type="button"
        role="switch"
        aria-checked={!!checked}
        aria-label={label}
        className={`switch ${checked ? "on" : ""}`}
        disabled={disabled}
        onClick={() => onChange(!checked)}
      >
        <span className="knob" />
      </button>
    </label>
  );
}

function StatusRow({ label, ok, text, neutralOff }) {
  const tone = ok ? "good" : neutralOff ? "off" : "bad";
  return (
    <div className="status-row">
      <span>{label}</span>
      <span className={`status-chip ${tone}`}>
        <span className="dot" /> {text}
      </span>
    </div>
  );
}

/** Shows what Supermemory remembers about this browser's user, with a way to erase it. */
function MemoryCard() {
  const [memories, setMemories] = useState(null); // null = not loaded yet
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);

  const run = async (fn) => {
    setBusy(true);
    setStatus("");
    try {
      await fn();
    } catch (e) {
      setStatus(e.message);
    } finally {
      setBusy(false);
    }
  };

  const load = () => run(async () => setMemories(await getMemory()));

  const forget = () => {
    if (!confirm("Forget everything the assistant remembers about you? This can't be undone.")) return;
    run(async () => {
      const n = await forgetMemory();
      setMemories([]);
      setStatus(`Forgot ${n} ${n === 1 ? "memory" : "memories"}.`);
    });
  };

  return (
    <section className="card">
      <h3 className="card-title">
        Memory
        {memories && <span className="card-meta">{memories.length} remembered</span>}
      </h3>
      <p className="card-desc">Facts the assistant learned about you in earlier chats. New facts can take a few seconds to appear.</p>
      {memories?.length > 0 && (
        <ul className="memory-list">
          {memories.map((m) => <li key={m.id}>{m.text}</li>)}
        </ul>
      )}
      {memories?.length === 0 && <p className="card-desc">Nothing remembered yet.</p>}
      {status && <p className="card-desc">{status}</p>}
      <div className="card-actions">
        <button className="btn btn-ghost btn-sm" onClick={load} disabled={busy}>
          <Icon name="refresh" size={13} /> {memories ? "Refresh" : "Show memories"}
        </button>
        <button className="btn btn-danger-ghost btn-sm" onClick={forget} disabled={busy}>
          <Icon name="trash" size={13} /> Forget me
        </button>
      </div>
    </section>
  );
}
