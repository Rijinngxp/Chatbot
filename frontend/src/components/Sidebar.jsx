import Icon from "./Icons.jsx";
import DocumentsPanel from "./DocumentsPanel.jsx";
import PipelinePanel from "./PipelinePanel.jsx";
import SettingsPanel from "./SettingsPanel.jsx";

const TABS = [
  { key: "documents", label: "Documents", icon: "file" },
  { key: "pipeline", label: "Pipeline", icon: "layers" },
  { key: "settings", label: "Settings", icon: "sliders" },
];

export default function Sidebar({ tab, onTab, config, docs, run, busy, memoryOn, onMemoryChange, user, onLogout }) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-mark"><Icon name="sparkles" size={16} /></div>
        <div>
          <div className="brand-name">Agentic RAG</div>
          <div className="brand-sub">Multi-agent research</div>
        </div>
      </div>

      <nav className="tabs" role="tablist">
        {TABS.map((t) => (
          <button
            key={t.key}
            role="tab"
            aria-selected={tab === t.key}
            className={`tab ${tab === t.key ? "active" : ""}`}
            onClick={() => onTab(t.key)}
          >
            <Icon name={t.icon} size={14} />
            {t.label}
            {t.key === "documents" && docs.items.length > 0 && <span className="tab-count">{docs.items.length}</span>}
            {t.key === "pipeline" && busy && <span className="live-dot" />}
          </button>
        ))}
      </nav>

      <div className="sidebar-body">
        {tab === "documents" && <DocumentsPanel config={config} docs={docs} />}
        {tab === "pipeline" && <PipelinePanel run={run} />}
        {tab === "settings" && <SettingsPanel config={config} memoryOn={memoryOn} onMemoryChange={onMemoryChange} />}
      </div>

      {user && (
        <div className="account">
          <span className="account-avatar" aria-hidden="true">{user.email[0].toUpperCase()}</span>
          <div className="account-text">
            <span className="account-email truncate" title={user.email}>{user.email}</span>
            <span className="account-sub">Signed in</span>
          </div>
          <button className="logout" onClick={onLogout} title="Log out">
            <Icon name="logout" size={15} />
            <span>Log out</span>
          </button>
        </div>
      )}
    </aside>
  );
}
