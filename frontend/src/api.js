const BASE = "/api";
const USER_KEY = "chatbot.userId";
const TOKEN_KEY = "chatbot.token";

export const newId = () => crypto.randomUUID();

/**
 * Anonymous id for this browser, used to scope long-term memory only when login is disabled
 * (ENABLE_AUTH=false). When logged in, the server uses the account's own id instead.
 */
export function userId() {
  try {
    let id = localStorage.getItem(USER_KEY);
    if (!id) {
      id = newId();
      localStorage.setItem(USER_KEY, id);
    }
    return id;
  } catch {
    // Storage blocked (e.g. private mode): memory still works for this page load.
    return (userId.fallback ??= newId());
  }
}

// ---------------------------------------------------------------- login session
let token = readToken();
let onUnauthorized = () => {};

function readToken() {
  try {
    return localStorage.getItem(TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

function setToken(value) {
  token = value || "";
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* storage blocked: the login lasts for this page load */
  }
}

export const hasToken = () => !!token;

/** Called when the server says the session is gone (expired or logged out elsewhere). */
export function setUnauthorizedHandler(fn) {
  onUnauthorized = fn;
}

/** fetch() with the login token attached; a 401 clears the session and returns to the login screen. */
async function apiFetch(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (token) headers.Authorization = `Bearer ${token}`;
  const r = await fetch(`${BASE}${path}`, { ...options, headers });
  if (r.status === 401 && !path.startsWith("/auth/")) {
    setToken("");
    onUnauthorized();
  }
  return r;
}

export async function signUp(email, password) {
  return startSession(await apiFetch("/auth/signup", jsonBody({ email, password })));
}

export async function logIn(email, password) {
  return startSession(await apiFetch("/auth/login", jsonBody({ email, password })));
}

/** Ends the session on the server too, so the token stops working everywhere. */
export async function logOut() {
  try {
    await apiFetch("/auth/logout", { method: "POST" });
  } finally {
    setToken("");
  }
}

/** The logged-in account, or null if there is no valid session. */
export async function getMe() {
  if (!token) return null;
  const r = await apiFetch("/auth/me");
  if (!r.ok) {
    setToken("");
    return null;
  }
  return r.json();
}

async function startSession(r) {
  if (!r.ok) throw new Error(await errorText(r));
  const body = await r.json();
  setToken(body.token);
  return body.user;
}

const jsonBody = (data) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(data),
});

// ---------------------------------------------------------------- app API
export async function getConfig() {
  const r = await fetch(`${BASE}/config`);
  return r.json();
}

export async function listDocuments() {
  const r = await apiFetch("/documents");
  if (!r.ok) throw new Error(await errorText(r));
  return r.json();
}

export async function uploadDocument(file) {
  const form = new FormData();
  form.append("file", file);
  const r = await apiFetch("/documents", { method: "POST", body: form });
  if (!r.ok) throw new Error(await errorText(r));
  return r.json();
}

/** Uploads a file and calls onEvent for every live ingestion step (extract, chunk, embed, store, index). */
export async function uploadDocumentStream(file, onEvent, signal) {
  const form = new FormData();
  form.append("file", file);
  const r = await apiFetch("/documents/stream", { method: "POST", body: form, signal });
  if (!r.ok || !r.body) throw new Error(await errorText(r));
  await readSSE(r, onEvent);
}

export async function deleteDocument(id) {
  const r = await apiFetch(`/documents/${id}`, { method: "DELETE" });
  if (!r.ok) throw new Error(await errorText(r));
}

/** What the assistant remembers about the logged-in user. */
export async function getMemory() {
  const r = await apiFetch("/memory", { headers: { "X-User-Id": userId() } });
  if (!r.ok) throw new Error(await errorText(r));
  return (await r.json()).memories;
}

/** Erases everything remembered about the logged-in user. */
export async function forgetMemory() {
  const r = await apiFetch("/memory", { method: "DELETE", headers: { "X-User-Id": userId() } });
  if (!r.ok) throw new Error(await errorText(r));
  return (await r.json()).deleted_memories;
}

/** POSTs a chat request and calls onEvent for every Server-Sent Event from the agent pipeline. */
export async function streamChat({ message, history, webSearch, useMemory, conversationId }, onEvent, signal) {
  const r = await apiFetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message,
      history,
      web_search: webSearch,
      use_memory: useMemory,
      user_id: userId(), // ignored by the server when logged in
      conversation_id: conversationId,
    }),
    signal,
  });
  if (!r.ok || !r.body) throw new Error(await errorText(r));
  await readSSE(r, onEvent);
}

/** Reads a Server-Sent Events response body and calls onEvent with each parsed `data:` payload. */
async function readSSE(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split("\n\n");
    buffer = events.pop();
    for (const evt of events) {
      const line = evt.split("\n").find((l) => l.startsWith("data: "));
      if (line) onEvent(JSON.parse(line.slice(6)));
    }
  }
}

async function errorText(r) {
  try {
    const body = await r.json();
    return body.detail || JSON.stringify(body);
  } catch {
    return `${r.status} ${r.statusText}`;
  }
}
