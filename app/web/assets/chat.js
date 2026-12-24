const workspace = document.querySelector(".workspace");
const dialogList = document.querySelector("#dialog-list");
const historyStatus = document.querySelector("#history-status");
const retryHistory = document.querySelector("#retry-history");
const newChat = document.querySelector("#new-chat");
const sidebarToggle = document.querySelector("#toggle-sidebar");
const sidebarScrim = document.querySelector("#sidebar-scrim");
const chatTitle = document.querySelector("#chat-title");
const deleteChat = document.querySelector("#delete-chat");
const chatScroll = document.querySelector("#chat-scroll");
const welcome = document.querySelector("#welcome");
const messages = document.querySelector("#messages");
const composer = document.querySelector("#composer");
const question = document.querySelector("#question");
const send = document.querySelector("#send");
const chatError = document.querySelector("#chat-error");
const questionLength = document.querySelector("#question-length");
const accessStatus = document.querySelector("#access-status");
const openAccessButton = document.querySelector("#open-access");
const accessDialog = document.querySelector("#access-dialog");
const accessForm = document.querySelector("#access-form");
const keyField = document.querySelector("#api-key");
const accessError = document.querySelector("#access-error");
const saveAccess = document.querySelector("#save-access");
const endSession = document.querySelector("#end-session");

const chatUrl = "/api/v1/chat";
const selectedChatKey = "confluence-rag-selected-chat";
const maxQuestionLength = 4000;
const mobileLayout = window.matchMedia("(max-width: 760px)");
const messageClock = new Intl.DateTimeFormat("ru-RU", { hour: "2-digit", minute: "2-digit" });
const messageDate = new Intl.DateTimeFormat("ru-RU", { dateStyle: "medium", timeStyle: "short" });
const threads = [];
let activeThread;
let signedIn = false;
let listLoading = false;
let sendAfterAccess = false;

function element(tag, className, content = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = content;
  return node;
}

function icon(name) {
  const node = element("span", `icon icon-${name}`);
  node.setAttribute("aria-hidden", "true");
  return node;
}

function threadTitle(thread) {
  const firstQuestion = thread.title || (thread.messages[0]?.text ?? thread.pending?.text);
  return firstQuestion ? firstQuestion.replace(/\s+/g, " ") : "Новый диалог";
}

function setSidebar(open) {
  workspace.classList.toggle("sidebar-open", open);
  sidebarScrim.hidden = !open;
  chatScroll.inert = open;
  composer.inert = open;
  sidebarToggle.setAttribute("aria-expanded", String(open));
  sidebarToggle.setAttribute("aria-label", open ? "Скрыть диалоги" : "Показать диалоги");
}

function selectThread(thread, focusSidebar = false) {
  activeThread = thread;
  rememberChat(thread.chatId);
  setSidebar(false);
  renderThreads();
  renderThread();
  if (focusSidebar) {
    const target = mobileLayout.matches ? sidebarToggle : dialogList.querySelector('[aria-current="true"]');
    target?.focus();
  }
  if (thread.chatId && !thread.loaded) loadThread(thread);
}

function makeThread(chatId = null, title = "") {
  return {
    chatId, title, loaded: !chatId, loading: false, messages: [],
    pending: null, deleting: false, draft: "", error: "", retry: null,
  };
}

function createThread() {
  const existing = threads.find(thread => !thread.chatId && !thread.messages.length && !thread.pending && !thread.draft);
  if (existing) {
    selectThread(existing);
    return;
  }
  const thread = makeThread();
  threads.unshift(thread);
  selectThread(thread);
}

function resetThreads(draft = "") {
  const thread = makeThread();
  thread.draft = draft;
  threads.splice(0, threads.length, thread);
  selectThread(thread);
}

function rememberChat(chatId) {
  if (!chatId) return;
  try { sessionStorage.setItem(selectedChatKey, chatId); } catch { /* Storage is optional. */ }
}

function rememberedChat() {
  try { return sessionStorage.getItem(selectedChatKey); } catch { return null; }
}

function renderThreads() {
  const focusedIndex = [...dialogList.children].findIndex(item => item.contains(document.activeElement));
  dialogList.replaceChildren(...threads.map(thread => {
    const name = threadTitle(thread);
    const item = document.createElement("li");
    const button = element("button", "dialog-item");
    button.type = "button";
    button.title = name;
    if (thread === activeThread) button.setAttribute("aria-current", "true");
    button.append(icon("dialog"), element("span", "dialog-name", name));
    button.addEventListener("click", () => selectThread(thread, true));
    item.append(button);
    return item;
  }));
  dialogList.children[focusedIndex]?.firstElementChild.focus();
}

function sourceReference(source, className, text) {
  if (source.url) {
    try {
      const url = new URL(source.url);
      if (["https:", "http:"].includes(url.protocol) && !url.username && !url.password) {
        const link = element("a", className, text);
        link.href = url.href;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        return link;
      }
    } catch (error) {
      if (!(error instanceof TypeError)) throw error;
    }
  }
  return element("span", className, text);
}

function renderMessageTime(sentAt) {
  const time = element("time", "message-time", messageClock.format(sentAt));
  time.dateTime = sentAt.toISOString();
  time.title = messageDate.format(sentAt);
  return time;
}

function renderMessage({ role, text, sentAt, sources = [] }) {
  const message = element("article", `message ${role}`);
  const body = element("div", "message-body");
  const copy = element("p", "message-text");
  if (role === "user") {
    message.setAttribute("aria-label", "Вы");
    copy.textContent = text;
    body.append(copy);
    if (sentAt) body.append(renderMessageTime(sentAt));
    message.append(body);
    return message;
  }

  const avatar = element("span", "message-icon");
  avatar.append(icon("book"));
  const meta = element("div", "message-meta");
  meta.append(element("h2", "message-name", "База знаний"));
  if (sentAt) meta.append(renderMessageTime(sentAt));
  body.append(meta, copy);
  const references = new Map(sources.map((source, index) => [String(source.chunk_id), { source, number: index + 1 }]));
  let offset = 0;
  for (const match of text.matchAll(/\[chunk:([1-9][0-9]*)\]/g)) {
    const reference = references.get(match[1]);
    if (!reference) continue;
    copy.append(text.slice(offset, match.index));
    const cite = sourceReference(reference.source, "citation", String(reference.number));
    cite.setAttribute("aria-label", `Источник ${reference.number}: ${reference.source.title}`);
    copy.append(cite);
    offset = match.index + match[0].length;
  }
  copy.append(text.slice(offset));

  if (sources.length) {
    const section = element("div", "sources");
    const list = element("ul", "source-list");
    sources.forEach((source, index) => {
      const item = document.createElement("li");
      item.append(sourceReference(source, "source-link", `${index + 1}. ${source.title}`));
      list.append(item);
    });
    section.append(element("h3", "message-name", "Источники"), list);
    body.append(section);
  }
  message.append(avatar, body);
  return message;
}

function updateComposer() {
  const length = [...activeThread.draft.trim()].length;
  const tooLong = length > maxQuestionLength;
  send.disabled = listLoading || !activeThread.loaded || Boolean(activeThread.pending || activeThread.deleting) || !length || tooLong;
  deleteChat.hidden = !(activeThread.chatId || activeThread.messages.length || activeThread.draft);
  deleteChat.disabled = listLoading || Boolean(activeThread.loading || activeThread.pending || activeThread.deleting);
  questionLength.hidden = !tooLong;
  questionLength.textContent = tooLong ? `${length} / ${maxQuestionLength}` : "";
  question.setAttribute("aria-invalid", String(tooLong));
}

function renderThread() {
  const thread = activeThread;
  chatTitle.textContent = threadTitle(thread);
  chatTitle.title = chatTitle.textContent;
  welcome.hidden = Boolean(thread.chatId || thread.messages.length || thread.pending);
  messages.hidden = !welcome.hidden;
  const entries = thread.messages.map(renderMessage);
  if (thread.loading) {
    const loading = element("p", "history-status", "Загружаю сообщения…");
    loading.setAttribute("role", "status");
    entries.push(loading);
  } else if (thread.chatId && !thread.loaded) {
    const retry = element("button", "secondary-button history-retry", "Повторить загрузку");
    retry.type = "button";
    retry.addEventListener("click", () => loadThread(thread));
    entries.push(retry);
  }
  if (thread.pending) {
    entries.push(renderMessage(thread.pending));
    const pending = renderMessage({ role: "pending", text: "Ищу ответ в базе знаний…" });
    pending.setAttribute("role", "status");
    entries.push(pending);
  }
  messages.replaceChildren(...entries);
  question.value = thread.draft;
  question.readOnly = !thread.loaded || Boolean(thread.pending || thread.deleting);
  chatError.textContent = thread.error;
  chatError.hidden = !thread.error;
  updateComposer();
  chatScroll.scrollTop = chatScroll.scrollHeight;
}

function setSignedIn(value) {
  signedIn = value;
  accessStatus.textContent = value ? "Вход выполнен" : "Ключ не задан";
  endSession.hidden = !value;
}

function expireSession(draft = "") {
  setSignedIn(false);
  resetThreads(draft);
  activeThread.error = "Сессия истекла. Введите действующий API-ключ.";
  renderThread();
}

function setHistoryStatus(text = "", failed = false) {
  historyStatus.textContent = text;
  historyStatus.hidden = !text;
  retryHistory.hidden = !failed;
}

async function restoreChats({ keepDraft = false } = {}) {
  if (listLoading) return;
  listLoading = true;
  openAccessButton.disabled = true;
  newChat.disabled = true;
  updateComposer();
  setHistoryStatus("Загружаю диалоги…");
  try {
    const response = await fetch(chatUrl);
    if (response.status === 401) {
      if (signedIn) expireSession(activeThread.draft);
      setHistoryStatus();
      return;
    }
    if (!response.ok) throw new Error("Chat list unavailable");
    setSignedIn(true);
    const { chats } = await response.json();
    const restored = chats.map(chat => (
      threads.find(thread => thread.chatId === chat.chat_id) ?? makeThread(chat.chat_id, chat.title)
    ));
    for (const thread of threads) {
      if (thread.chatId && !restored.includes(thread)) restored.push(thread);
    }
    if (restored.length) {
      const current = activeThread;
      const selectedChat = rememberedChat();
      const target = keepDraft || current.draft.trim()
        ? current
        : restored.find(thread => thread.chatId === selectedChat) ?? restored[0];
      if (!restored.includes(target)) restored.unshift(target);
      threads.splice(0, threads.length, ...restored);
      selectThread(target);
    }
    setHistoryStatus();
  } catch {
    setHistoryStatus("Не удалось загрузить диалоги.", true);
  } finally {
    listLoading = false;
    newChat.disabled = false;
    openAccessButton.disabled = false;
    updateComposer();
  }
}

async function loadThread(thread) {
  if (thread.loading || thread.loaded) return;
  thread.loading = true;
  thread.error = "";
  if (thread === activeThread) renderThread();
  try {
    const response = await fetch(`${chatUrl}/${encodeURIComponent(thread.chatId)}`);
    if (!threads.includes(thread)) return;
    if (response.status === 401) {
      expireSession(activeThread.draft);
      return;
    }
    const payload = await response.json();
    if (!threads.includes(thread)) return;
    if (!response.ok) {
      thread.error = payload.detail?.message || "Не удалось загрузить сообщения.";
      return;
    }
    thread.messages = payload.turns.flatMap(turn => {
      const sentAt = turn.created_at ? new Date(turn.created_at) : null;
      return [
        { role: "user", text: turn.question, sentAt },
        { role: "assistant", text: turn.answer, sentAt, sources: turn.sources },
      ];
    });
    thread.loaded = true;
  } catch {
    thread.error = "Не удалось загрузить сообщения. Проверьте подключение и повторите попытку.";
  } finally {
    thread.loading = false;
    if (thread === activeThread) renderThread();
  }
}

function openAccess(resume = false) {
  sendAfterAccess = resume;
  keyField.value = "";
  keyField.setCustomValidity("");
  accessError.hidden = true;
  accessDialog.showModal();
}

async function sendQuestion(thread) {
  const text = thread.draft.trim();
  const body = { message: text };
  if (thread.chatId) {
    body.chat_id = thread.chatId;
    body.message_id = thread.retry?.text === text ? thread.retry.id : window.crypto.randomUUID?.();
    thread.retry = { text, id: body.message_id };
  }
  const userMessage = { role: "user", text, sentAt: new Date() };
  thread.pending = userMessage;
  thread.draft = "";
  thread.error = "";
  renderThreads();
  renderThread();

  try {
    const response = await fetch(chatUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!threads.includes(thread)) return;
    if (response.status === 401) {
      expireSession(thread === activeThread ? text : activeThread.draft);
    } else {
      const payload = await response.json();
      if (!threads.includes(thread)) return;
      if (response.ok && typeof payload.answer === "string" && Array.isArray(payload.sources)) {
        thread.chatId = payload.chat_id ?? thread.chatId;
        if (thread === activeThread) rememberChat(thread.chatId);
        thread.retry = null;
        thread.messages.push(userMessage, {
          role: "assistant",
          text: payload.answer,
          sentAt: new Date(),
          sources: payload.sources,
        });
      } else {
        thread.error = payload.detail?.message || "Не удалось получить ответ. Попробуйте ещё раз.";
        const retryAfter = Number(response.headers.get("Retry-After"));
        if (Number.isInteger(retryAfter) && retryAfter > 0) {
          thread.error += ` Повторите отправку через ${retryAfter} сек.`;
        }
      }
    }
  } catch {
    thread.error = "Не удалось получить ответ. Проверьте подключение и повторите отправку.";
  } finally {
    thread.pending = null;
    if (thread.error) thread.draft = text;
    if (threads.includes(thread)) renderThreads();
    if (thread === activeThread) renderThread();
  }
}

deleteChat.addEventListener("click", async () => {
  const thread = activeThread;
  if (thread.loading || thread.pending || thread.deleting) return;
  if (!window.confirm("Удалить диалог и его историю?")) return;

  thread.deleting = true;
  thread.error = "";
  renderThread();
  try {
    if (thread.chatId) {
      const response = await fetch(`${chatUrl}/${encodeURIComponent(thread.chatId)}`, {
        method: "DELETE",
      });
      if (!threads.includes(thread)) return;
      if (response.status === 401) {
        expireSession(activeThread.draft);
        return;
      }
      if (response.status !== 204) {
        const payload = await response.json();
        thread.error = payload.detail?.message || "Не удалось удалить диалог. Попробуйте ещё раз.";
        return;
      }
    }

    const index = threads.indexOf(thread);
    threads.splice(index, 1);
    if (activeThread === thread) {
      const next = threads[Math.min(index, threads.length - 1)];
      if (next) selectThread(next);
      else createThread();
      question.focus();
    } else {
      renderThreads();
    }
  } catch {
    thread.error = "Не удалось удалить диалог. Проверьте подключение и повторите попытку.";
  } finally {
    thread.deleting = false;
    if (thread === activeThread) renderThread();
  }
});

newChat.addEventListener("click", () => {
  createThread();
  question.focus();
});

sidebarToggle.addEventListener("click", () => {
  const open = sidebarScrim.hidden;
  setSidebar(open);
  if (open) newChat.focus();
});
sidebarScrim.addEventListener("click", () => {
  setSidebar(false);
  sidebarToggle.focus();
});
mobileLayout.addEventListener("change", () => setSidebar(false));
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !sidebarScrim.hidden && !accessDialog.open) {
    setSidebar(false);
    sidebarToggle.focus();
  }
});

for (const prompt of document.querySelectorAll(".prompts button")) {
  prompt.addEventListener("click", () => {
    question.value = prompt.firstChild.textContent.trim();
    activeThread.draft = question.value;
    updateComposer();
    question.focus();
  });
}

question.addEventListener("input", () => {
  activeThread.draft = question.value;
  updateComposer();
});

question.addEventListener("keydown", event => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || mobileLayout.matches) return;
  event.preventDefault();
  if (!send.disabled) composer.requestSubmit();
});

composer.addEventListener("submit", event => {
  event.preventDefault();
  if (send.disabled) return;
  if (!signedIn) {
    openAccess(true);
    return;
  }
  sendQuestion(activeThread);
});

openAccessButton.addEventListener("click", () => openAccess());
retryHistory.addEventListener("click", () => restoreChats());
document.querySelector("#cancel-access").addEventListener("click", () => accessDialog.close());
keyField.addEventListener("input", () => keyField.setCustomValidity(""));
accessForm.addEventListener("submit", async event => {
  event.preventDefault();
  if (saveAccess.disabled) return;
  const key = keyField.value.trim();
  if (!/^[!-~]{24,}$/.test(key)) {
    keyField.setCustomValidity("Введите API-ключ длиной от 24 символов без пробелов.");
    keyField.reportValidity();
    return;
  }
  setAccessBusy(true);
  try {
    const response = await fetch(`${chatUrl}/session`, {
      method: "POST",
      headers: { "Authorization": `Bearer ${key}` },
    });
    if (response.status !== 204) {
      showAccessError(response.status === 401 ? "Ключ не принят." : "Не удалось войти. Попробуйте ещё раз.");
      return;
    }
    const resume = sendAfterAccess;
    resetThreads(resume ? activeThread.draft : "");
    setSignedIn(true);
    accessDialog.close();
    await restoreChats({ keepDraft: resume });
    if (resume && signedIn) composer.requestSubmit();
  } catch {
    showAccessError("Не удалось войти. Проверьте подключение и повторите попытку.");
  } finally {
    setAccessBusy(false);
  }
});
accessDialog.addEventListener("close", () => {
  keyField.value = "";
});

function showAccessError(message) {
  accessError.textContent = message;
  accessError.hidden = false;
}

function setAccessBusy(busy) {
  saveAccess.disabled = busy;
  endSession.disabled = busy;
  if (busy) accessError.hidden = true;
}

endSession.addEventListener("click", async () => {
  setAccessBusy(true);
  try {
    const response = await fetch(`${chatUrl}/session`, { method: "DELETE" });
    if (response.status !== 204) throw new Error("Web session not cleared");
    setSignedIn(false);
    setHistoryStatus();
    resetThreads();
    accessDialog.close();
  } catch {
    showAccessError("Не удалось выйти. Попробуйте ещё раз.");
  } finally {
    setAccessBusy(false);
  }
});

createThread();
restoreChats();
