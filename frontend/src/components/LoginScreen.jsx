import { useState } from "react";
import Icon from "./Icons.jsx";
import { logIn, signUp } from "../api.js";

// Log in / create account. Accounts are shared with the Streamlit app.
export default function LoginScreen({ onLoggedIn }) {
  const [mode, setMode] = useState("login"); // login | signup
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const signup = mode === "signup";

  const switchMode = (next) => {
    setMode(next);
    setError("");
    setPassword("");
    setConfirm("");
  };

  const submit = async (e) => {
    e.preventDefault();
    setError("");
    if (signup && password !== confirm) {
      setError("The passwords don't match.");
      return;
    }
    setBusy(true);
    try {
      const user = signup ? await signUp(email, password) : await logIn(email, password);
      onLoggedIn(user);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="auth">
      <div className="auth-card">
        <div className="auth-brand">
          <div className="brand-mark"><Icon name="sparkles" size={16} /></div>
          <span>Research Assistant</span>
        </div>
        <h1>{signup ? "Create your account" : "Welcome back"}</h1>
        <p className="auth-sub">
          {signup ? "Your chats and memory stay private to your account." : "Log in to continue to your workspace."}
        </p>

        <div className="auth-tabs" role="tablist">
          <button type="button" role="tab" aria-selected={!signup} className={!signup ? "active" : ""} onClick={() => switchMode("login")}>
            Log in
          </button>
          <button type="button" role="tab" aria-selected={signup} className={signup ? "active" : ""} onClick={() => switchMode("signup")}>
            Create account
          </button>
        </div>

        <form onSubmit={submit} className="auth-form">
          <label>
            <span>Email</span>
            <input type="email" autoComplete="email" required autoFocus value={email} onChange={(e) => setEmail(e.target.value)} placeholder="you@company.com" />
          </label>
          <label>
            <span>Password</span>
            <input
              type="password"
              autoComplete={signup ? "new-password" : "current-password"}
              required
              minLength={signup ? 8 : undefined}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder={signup ? "At least 8 characters" : "Your password"}
            />
          </label>
          {signup && (
            <label>
              <span>Confirm password</span>
              <input type="password" autoComplete="new-password" required value={confirm} onChange={(e) => setConfirm(e.target.value)} placeholder="Repeat your password" />
            </label>
          )}

          {error && <div className="auth-error"><Icon name="alert" size={14} /> {error}</div>}

          <button type="submit" className="auth-submit" disabled={busy}>
            {busy ? <span className="spinner on-dark" /> : signup ? "Create account" : "Log in"}
          </button>
        </form>
      </div>
    </div>
  );
}
