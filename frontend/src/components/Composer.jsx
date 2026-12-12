import { useRef, useState } from "react";
import Icon from "./Icons.jsx";

// Message box: the text, a Web search switch and the send button. Other options live in Settings.
export default function Composer({ busy, onSend, onStop, webAvailable }) {
  const [text, setText] = useState("");
  const [web, setWeb] = useState(false); // on = search the web instead of your documents
  const inputRef = useRef(null);
  const webOn = web && webAvailable;

  const submit = () => {
    if (!text.trim() || busy) return;
    onSend(text.trim(), webOn);
    setText("");
    inputRef.current?.focus();
  };

  return (
    <div className="composer-wrap">
      <div className="composer">
        <textarea
          ref={inputRef}
          value={text}
          rows={1}
          placeholder="Ask anything…"
          aria-label="Message"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submit();
            }
          }}
        />
        <div className="composer-bar">
          <button
            type="button"
            role="switch"
            aria-checked={webOn}
            className={`web-switch ${webOn ? "on" : ""}`}
            disabled={!webAvailable}
            title={webAvailable ? "Search the web instead of your documents" : "Web search is disabled (ENABLE_WEB_SEARCH / TAVILY_API_KEY)"}
            onClick={() => setWeb((v) => !v)}
          >
            <Icon name="globe" size={15} />
            <span>Web search</span>
            <span className="switch" aria-hidden="true"><span className="knob" /></span>
          </button>

          {busy ? (
            <button type="button" className="send stop" onClick={onStop} title="Stop generating" aria-label="Stop generating">
              <Icon name="stop" size={13} />
            </button>
          ) : (
            <button type="button" className="send" onClick={submit} disabled={!text.trim()} title="Send" aria-label="Send">
              <Icon name="send" size={16} strokeWidth={2.4} />
            </button>
          )}
        </div>
      </div>
      <div className="composer-hint">
        <span className={`mode ${webOn ? "web" : ""}`}>
          <Icon name={webOn ? "globe" : "database"} size={12} />
          {webOn ? "Searching the web" : "Searching your documents"}
        </span>
        <span>Enter to send · Shift + Enter for a new line</span>
      </div>
    </div>
  );
}
