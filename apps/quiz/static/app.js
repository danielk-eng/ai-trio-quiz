/* Вечерняя викторина: газета заголовков Wikipedia → викторина. */
"use strict";

const $ = (sel) => document.querySelector(sel);
const api = async (path, opts) => {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  return r.json();
};
const post = (path, body) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify(body || {}) });
const del = (path) => api(path, { method: "DELETE" });
const fmtDT = (ts) =>
  new Date(ts * 1000).toLocaleString("ru-RU",
    { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
const fmtDay = (iso) =>
  new Date(iso + "T12:00:00").toLocaleDateString("ru-RU",
    { day: "numeric", month: "long" });
const fmtInterval = (days) =>
  days < 1 ? `${Math.round(days * 1440)} мин` :
  days < 30 ? `${Math.round(days)} дн.` : `${(days / 30).toFixed(1)} мес.`;
const GEN_LABEL = { llm: "LLM", offline: "офлайн", "offline-fallback": "офлайн*" };
const FMT_LABEL = { choice: "выбор", bool: "верно/неверно", text: "свободный ответ" };
const STAGE_LABEL = { materials: "материалы", questions: "вопросы",
                      check: "проверка" };
const esc = (s) => String(s ?? "").replace(/[&<>"]/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const LETTERS = ["А", "Б", "В", "Г", "Д", "Е"];

/* ---------- tabs & theme ---------- */
function showTab(name) {
  document.querySelectorAll(".tab").forEach((x) =>
    x.classList.toggle("active", x.dataset.tab === name));
  document.querySelectorAll(".tab-page").forEach((x) =>
    x.classList.toggle("active", x.id === "tab-" + name));
}
document.querySelectorAll(".tab").forEach((b) =>
  b.addEventListener("click", () => {
    showTab(b.dataset.tab);
    if (b.dataset.tab === "adaptation") loadAdaptation();
    if (b.dataset.tab === "history") loadHistory();
    if (b.dataset.tab === "review") loadReview();
    if (b.dataset.tab === "stats") loadStats();
    if (b.dataset.tab === "profile") loadProfile();
  }));

const setTheme = (t) => {
  document.documentElement.dataset.theme = t;
  localStorage.setItem("quiz-theme", t);
  $("#theme-toggle").textContent =
    t === "dark" ? "дневной выпуск ◑" : "ночной выпуск ◐";
};
$("#theme-toggle").addEventListener("click", () =>
  setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
setTheme(localStorage.getItem("quiz-theme") || "light");

$("#dateline").textContent = new Date().toLocaleDateString("ru-RU",
  { weekday: "long", day: "numeric", month: "long", year: "numeric" });

/* ---------- health ---------- */
async function loadHealth() {
  const h = await api("api/health");
  $("#llm-badge").textContent = h.llm.offline ? "печать: офлайн" : "печать: " + h.llm.model;
  $("#sb-llm").textContent = h.llm.offline
    ? "Генерация: офлайн-шаблоны" : "Генерация: " + h.llm.model;
  $("#sb-trends").textContent = h.trends.demo
    ? "Темы: демо-набор" : `Темы: Wikipedia ${h.trends.day}`;
}

/* ---------- анкета читателя ---------- */
let profile = null;
const selInterests = new Set();
const AGE_PRESETS = [
  { label: "до 18", min: null, max: 17 },
  { label: "18–24", min: 18, max: 24 },
  { label: "25–30", min: 25, max: 30 },
  { label: "30+", min: 30, max: null },
];

function updateProfileBadge(d) {
  const parts = [];
  if (d.interests.length) parts.push(d.interests.join(", "));
  if (d.age_label) parts.push("возраст " + d.age_label +
    (d.band_label ? ` · ${d.band_label}` : ""));
  $("#sb-profile").textContent = parts.length
    ? "Читатель: " + parts.join(" · ") : "анкета не заполнена";
}

function renderInterestChips() {
  const box = $("#interest-chips");
  const presetLower = new Set(profile.presets.map((p) => p.toLowerCase()));
  const custom = profile.interests.filter(
    (i) => !presetLower.has(i.toLowerCase()));
  box.innerHTML = "";
  const mk = (label, isCustom) => {
    const b = document.createElement("button");
    b.className = "chip" + (selInterests.has(label.toLowerCase()) ? " on" : "");
    b.textContent = label + (isCustom ? " ×" : "");
    b.addEventListener("click", () => {
      const key = label.toLowerCase();
      if (selInterests.has(key)) selInterests.delete(key);
      else selInterests.add(key);
      b.classList.toggle("on");
    });
    box.appendChild(b);
  };
  profile.presets.forEach((p) => mk(p, false));
  custom.forEach((c) => mk(c, true));
}

function renderAgePresets() {
  const box = $("#age-presets");
  if (box.dataset.done) return;
  box.dataset.done = "1";
  AGE_PRESETS.forEach((p) => {
    const b = document.createElement("button");
    b.className = "chip";
    b.textContent = p.label;
    b.addEventListener("click", () => {
      $("#age-min").value = p.min ?? "";
      $("#age-max").value = p.max ?? "";
    });
    box.appendChild(b);
  });
}

async function loadProfile() {
  profile = await api("/api/profile");
  selInterests.clear();
  profile.interests.forEach((i) => selInterests.add(i.toLowerCase()));
  renderInterestChips();
  renderAgePresets();
  $("#age-min").value = profile.age_min ?? "";
  $("#age-max").value = profile.age_max ?? "";
  updateProfileBadge(profile);
  $("#profile-status").textContent = profile.band_label
    ? `полоса аудитории: ${profile.band_label} (${profile.band_note})`
    : "";
}

async function saveProfile(clear) {
  const custom = clear ? [] : $("#interest-custom").value
    .split(",").map((s) => s.trim()).filter(Boolean);
  // Чипы хранят ключ в нижнем регистре — возвращаем каноническое
  // написание пресета или сохранённой рубрики.
  const canon = (key) => {
    const p = profile.presets.find((x) => x.toLowerCase() === key);
    if (p) return p;
    return profile.interests.find((i) => i.toLowerCase() === key) || key;
  };
  const interests = clear ? [] : [...new Set(
    [...selInterests].map(canon).concat(custom))].slice(0, 8);
  const num = (v) => (v === "" || v == null ? null : parseInt(v, 10));
  const body = clear ? { interests: [], age_min: null, age_max: null }
    : { interests, age_min: num($("#age-min").value),
        age_max: num($("#age-max").value) };
  try {
    profile = await post("/api/profile", body);
    $("#profile-status").textContent = clear
      ? "анкета очищена" : "анкета сохранена — полоса обновлена";
    $("#interest-custom").value = "";
    selInterests.clear();
    profile.interests.forEach((i) => selInterests.add(i.toLowerCase()));
    updateProfileBadge(profile);
    loadTopics();
    loadProfile();
  } catch (e) {
    alert("Не удалось сохранить анкету: " + e.message);
  }
}
$("#profile-save").addEventListener("click", () => saveProfile(false));
$("#profile-clear").addEventListener("click", () => saveProfile(true));

/* ---------- «подобрано для тебя» ---------- */
async function loadForYou() {
  const box = $("#for-you");
  let d;
  try { d = await api("/api/personal-topics"); }
  catch { box.innerHTML = ""; return; }
  if (!d.topics || !d.topics.length) {
    box.innerHTML = profile && !profile.interests.length
      ? `<div class="for-you"><div class="fy-kicker">подобрано для тебя</div>
         <p class="hint">Анкета не заполнена — <button class="linklike"
           id="fy-profile">заполните её</button>, и редакция подберёт
         темы под ваши интересы.</p></div>`
      : "";
    const b = box.querySelector("#fy-profile");
    if (b) b.addEventListener("click", () => showTab("profile"));
    return;
  }
  box.innerHTML = `<div class="for-you"><div class="fy-kicker">подобрано для тебя</div>
    <div class="fy-sub">по анкете читателя${profile && profile.age_label
      ? " · возраст " + profile.age_label +
        (profile.band_label ? " (" + profile.band_label + ")" : "")
      : ""} · ${d.interests.join(", ")}</div>
    <div class="topics-grid" id="fy-grid"></div></div>`;
  const grid = box.querySelector("#fy-grid");
  for (const t of d.topics) {
    const card = document.createElement("div");
    card.className = "topic-card";
    card.innerHTML = `
      <div class="topic-rank">${t.source === "wiki" ? "поиск Wikipedia" : "рубрика редакции"}</div>
      <div class="topic-title">${t.title}</div>
      <div class="topic-meta">
        <span class="interest-note">по интересу «${t.matched.join("», «")}»</span>
      </div>
      <button class="btn small">Составить викторину</button>
      <button class="btn small" data-batch>Набор ×5</button>`;
    card.querySelector("button").addEventListener("click", (e) =>
      startQuiz(t.article, e.target));
    card.querySelector("[data-batch]").addEventListener("click", (e) =>
      startBatch(t.article, e.target));
    grid.appendChild(card);
  }
}

/* ---------- темы + викторина дня ---------- */
const blitzMode = () => $("#blitz-mode").checked;

async function loadTopics() {
  const list = $("#topics-list");
  list.innerHTML = "<p class='hint'>Верстаем полосу…</p>";
  const data = await api("api/topics");
  $("#demo-notice").classList.toggle("hidden", !data.demo);
  $("#trend-day").textContent = data.day || "—";
  $("#sb-trends").textContent = data.demo
    ? "Темы: демо-набор" : `Темы: Wikipedia ${data.day}`;
  $("#daily-sub").textContent =
    `пять главных тем выпуска ${data.day ? "от " + fmtDay(data.day) : ""} · по паре вопросов из каждой`;
  const grid = document.createElement("div");
  grid.className = "topics-grid";
  for (const t of data.topics) {
    const card = document.createElement("div");
    card.className = "topic-card";
    card.innerHTML = `
      <div class="topic-rank">№ ${t.rank} · тираж ${t.views.toLocaleString("ru-RU")}</div>
      <div class="topic-title">${t.title}</div>
      <div class="topic-meta">
        <span class="interest-note">интерес читателя: ${Math.round(t.interest * 100)}%</span>
      </div>
      <button class="btn small">Составить викторину</button>
      <button class="btn small" data-batch>Набор ×5</button>`;
    card.querySelector("button").addEventListener("click", (e) =>
      startQuiz(t.article, e.target));
    card.querySelector("[data-batch]").addEventListener("click", (e) =>
      startBatch(t.article, e.target));
    grid.appendChild(card);
  }
  list.innerHTML = "";
  list.appendChild(grid);
  loadDailyHistory();
  loadForYou();
}

async function loadDailyHistory() {
  const h = await api("api/daily/history");
  const box = $("#daily-history");
  if (!h.days.length) {
    box.innerHTML = "<span class='hint'>сегодняшний выпуск ещё не свёрстан</span>";
    return;
  }
  box.innerHTML = "Прошлые выпуски: " + h.days.slice(0, 6).map((d) => `
    <span class="dh-row">${fmtDay(d.day)} — ${d.attempts
      ? `${Math.round((d.best || 0) * 100)}%${d.points ? ", " + d.points + " очк." : ""}`
      : "не пройдена"}</span>`).join("");
}

$("#daily-start").addEventListener("click", async (e) => {
  const btn = e.target;
  btn.disabled = true; btn.textContent = "Верстаем…";
  try {
    const q = await post("api/daily", { mode: blitzMode() ? "blitz" : "normal" });
    beginQuiz(q);
  } catch (err) {
    alert("Не удалось собрать викторину дня: " + err.message);
  } finally {
    btn.disabled = false; btn.textContent = "Играть";
  }
});
$("#refresh-topics").addEventListener("click", async () => {
  $("#topics-list").innerHTML = "<p class='hint'>Обновление трендов…</p>";
  await post("api/topics/refresh");
  loadTopics();
});
$("#custom-create").addEventListener("click", (e) => {
  const topic = $("#custom-topic").value.trim();
  if (topic) startQuiz(topic, e.target);
});
$("#custom-batch").addEventListener("click", (e) => {
  const topic = $("#custom-topic").value.trim();
  if (topic) startBatch(topic, e.target);
});
$("#custom-topic").addEventListener("keydown", (e) => {
  if (e.key === "Enter") $("#custom-create").click();
});

/* ---------- викторина ---------- */
let quiz = null, qIndex = 0, answers = [], times = [], skips = [],
    verdicts = [], life = { fifty: 0, skip: 0 }, points = 0, streak = 0,
    answered = false, qStart = 0, timerInt = null, editing = false;

async function startQuiz(topic, btn) {
  btn.disabled = true;
  btn.textContent = "Верстаем…";
  try {
    quiz = await post("api/quizzes",
                      { topic, mode: blitzMode() ? "blitz" : "normal" });
  } catch (e) {
    alert("Не удалось создать викторину: " + e.message);
    return;
  } finally {
    btn.disabled = false;
    btn.textContent = "Составить викторину";
  }
  $("#custom-topic").value = "";
  beginQuiz(quiz);
}

/* ---------- набор из 5 опросников ---------- */
let batchTopic = "";

async function startBatch(topic, btn) {
  batchTopic = topic;
  btn.disabled = true;
  btn.textContent = "Верстаем…";
  const panel = $("#batch-panel");
  panel.classList.remove("hidden");
  panel.innerHTML = `<div class="batch-progress">
    Свёрстываем набор из 5 опросников по теме «${esc(topic)}»:
    материалы → вопросы → проверка…</div>`;
  showTab("quiz");
  try {
    const res = await post("api/quizzes/batch",
      { topic, mode: blitzMode() ? "blitz" : "normal" });
    renderBatch(res);
  } catch (e) {
    panel.innerHTML = `<div class="notice">Не удалось собрать набор: ${esc(e.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Набор ×5";
  }
}

function renderBatch(res) {
  const panel = $("#batch-panel");
  if (!res.ok) {
    const stages = (res.stages || []).map((s) => `
      <div class="stage-row ${s.ok ? "ok" : "no"}">
        <span class="stage-mark">${s.ok ? "✓" : "✗"}</span>
        <span class="stage-name">${STAGE_LABEL[s.stage] || s.stage}</span>
        <span class="stage-detail">${esc(s.detail || s.error || "")}</span>
      </div>`).join("");
    panel.innerHTML = `<div class="batch-box">
      <div class="kicker">набор опросников</div>
      <div class="headline" style="font-size:20px">Сборка остановлена</div>
      <p class="hint">${esc(res.error || "Неизвестная ошибка")}</p>
      <div class="stages">${stages}</div>
      <button class="btn" id="batch-retry">Повторить</button>
    </div>`;
    panel.querySelector("#batch-retry").addEventListener("click", () =>
      startBatch(batchTopic, document.createElement("button")));
    return;
  }
  const m = res.materials || {};
  const stages = (res.stages || []).map((s) => `
    <div class="stage-row ${s.ok ? "ok" : "no"}">
      <span class="stage-mark">${s.ok ? "✓" : "✗"}</span>
      <span class="stage-name">${STAGE_LABEL[s.stage] || s.stage}${s.preset ? " · " + esc(s.preset) : ""}</span>
      <span class="stage-detail">${esc(s.detail || s.error || "")}</span>
    </div>`).join("");
  const cards = res.quizzes.map((q) => `
    <div class="batch-quiz">
      <div class="bq-head">
        <span class="bq-preset">${esc(q.preset_label || "Опросник")}</span>
        <span class="status-badge st-${esc(q.status)}">${esc(q.status_label || q.status)}</span>
      </div>
      <div class="bq-meta">${q.questions.length} вопр. · ${GEN_LABEL[q.generator] || q.generator}</div>
      <div class="bq-actions">
        <button class="btn small primary" data-play="${q.id}">Играть</button>
        <button class="btn small" data-edit="${q.id}">Править</button>
      </div>
    </div>`).join("");
  const errs = (res.errors || []).map((e) =>
    `<div class="stage-row no"><span class="stage-mark">✗</span>
     <span class="stage-name">${esc(e.label)}</span>
     <span class="stage-detail">${esc(e.error)}</span></div>`).join("");
  panel.innerHTML = `<div class="batch-box">
    <div class="kicker">набор опросников · ${esc(res.title || res.topic)}</div>
    <div class="headline" style="font-size:20px">${res.quizzes.length} выпусков сверстано</div>
    ${m.popularity_note ? `<p class="hint">${esc(m.popularity_note)}</p>` : ""}
    ${m.url ? `<p class="hint">Материалы: <a href="${esc(m.url)}" target="_blank" rel="noopener">${esc(m.title || m.article)} — Wikipedia</a></p>` : ""}
    <div class="stages">${stages}${errs}</div>
    <div class="batch-grid">${cards}</div>
    <button class="btn" id="batch-retry">Переверстать набор</button>
  </div>`;
  panel.querySelectorAll("[data-play]").forEach((b) =>
    b.addEventListener("click", async () => {
      const q = await api(`api/quizzes/${b.dataset.play}`);
      $("#batch-panel").classList.add("hidden");
      beginQuiz(q);
    }));
  panel.querySelectorAll("[data-edit]").forEach((b) =>
    b.addEventListener("click", async () => {
      const q = await api(`api/quizzes/${b.dataset.edit}?editor=1`);
      $("#batch-panel").classList.add("hidden");
      beginQuiz(q);
      editing = true;
      $("#quiz-edit").classList.remove("hidden");
      $("#quiz-play").classList.add("hidden");
      $("#quiz-edit-toggle").textContent = "К вопросам";
      renderEditor();
    }));
  panel.querySelector("#batch-retry").addEventListener("click", () =>
    startBatch(batchTopic, document.createElement("button")));
}

function beginQuiz(q) {
  quiz = q;
  $("#batch-panel").classList.add("hidden");
  $("#quiz-materials").classList.add("hidden");
  qIndex = 0;
  answers = new Array(q.questions.length).fill(null);
  times = new Array(q.questions.length).fill(null);
  verdicts = new Array(q.questions.length).fill(null);
  skips = []; life = { fifty: 0, skip: 0 };
  points = 0; streak = 0; editing = false;
  $("#quiz-empty").classList.add("hidden");
  $("#quiz-result").classList.add("hidden");
  $("#quiz-edit").classList.add("hidden");
  $("#quiz-play").classList.remove("hidden");
  $("#quiz-title").textContent = "«" + quiz.title + "»";
  $("#quiz-kicker").textContent =
    (quiz.kind === "daily" ? "викторина дня" : "викторина") +
    (quiz.preset_label ? " · " + quiz.preset_label : "") +
    (quiz.mode === "blitz" ? " · блиц" : "");
  $("#quiz-gen").textContent = GEN_LABEL[quiz.generator] || quiz.generator;
  const st = $("#quiz-status");
  st.textContent = quiz.status_label || quiz.status || "черновик";
  st.className = "badge status-badge st-" + (quiz.status || "draft");
  $("#life-fifty").textContent = "50/50";
  $("#life-fifty").disabled = false;
  $("#life-skip").textContent = "Пропуск ×2";
  $("#life-skip").disabled = false;
  $("#hud-timer-wrap").classList.toggle("hidden", quiz.mode !== "blitz");
  updateHud();
  showTab("quiz");
  renderQuestion();
}

function updateHud() {
  $("#hud-points").textContent = points;
  $("#hud-combo").textContent = "×" + streak;
}

/* ---------- исходные материалы и провенанс ---------- */
function imgWithRetry(src, alt) {
  const img = document.createElement("img");
  img.src = src; img.alt = alt || "иллюстрация к статье";
  img.addEventListener("error", () => {
    img.replaceWith(Object.assign(document.createElement("span"), {
      className: "img-retry",
      textContent: "иллюстрация не загрузилась ",
    }));
    const wrap = img.parentElement;
    if (!wrap) return;
    const btn = document.createElement("button");
    btn.className = "btn small"; btn.textContent = "повторить";
    btn.addEventListener("click", () => {
      btn.remove();
      wrap.appendChild(imgWithRetry(src + (src.includes("?") ? "&" : "?") + "r=" + Date.now(), alt));
    });
    wrap.querySelector(".img-retry")?.after(btn);
  }, { once: true });
  return img;
}

async function toggleMaterials() {
  const box = $("#quiz-materials");
  if (!box.classList.contains("hidden")) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  box.innerHTML = "<p class='hint'>Собираем материалы…</p>";
  try {
    const m = await api(`api/quizzes/${quiz.id}/materials`);
    const frags = (m.fragments || []).map((f) => `
      <li>${esc(f.excerpt)}${f.url
        ? ` <a href="${esc(f.url)}" target="_blank" rel="noopener">источник</a>` : ""}</li>`).join("");
    box.innerHTML = `<div class="materials">
      <div class="kicker">исходные материалы выпуска</div>
      <div class="mat-row">
        ${m.image ? `<div class="mat-img">${imgWithRetry(m.image, m.title)}</div>` : ""}
        <div>
          <div class="mat-title">${m.url
            ? `<a href="${esc(m.url)}" target="_blank" rel="noopener">${esc(m.title)}</a>`
            : esc(m.title)}</div>
          <div class="mat-meta">${m.preset_label ? esc(m.preset_label) + " · " : ""}${GEN_LABEL[m.generator] || m.generator || ""} · ${m.questions_count || 0} вопросов</div>
          <p class="hint">${esc(m.popularity_note || "")}</p>
          ${m.summary ? `<p class="hint mat-summary">${esc(m.summary)}</p>` : ""}
        </div>
      </div>
      ${frags ? `<div class="mat-frags"><b>Фрагменты-основания вопросов:</b><ul>${frags}</ul></div>` : ""}
    </div>`;
  } catch (e) {
    box.innerHTML = `<p class="hint">Материалы недоступны: ${esc(e.message)}</p>`;
  }
}
$("#quiz-materials-btn").addEventListener("click", toggleMaterials);

function renderToc() {
  $("#toc-progress").innerHTML = quiz.questions.map((q, i) => {
    let cls = "";
    if (skips.includes(i)) cls = "skip";
    else if (verdicts[i] === true) cls = "done";
    else if (verdicts[i] === false) cls = "miss";
    if (i === qIndex) cls += " now";
    return `<span class="toc-item ${cls}">в.${i + 1}<span class="dots"></span></span>`;
  }).join("");
}

function stopTimer() { if (timerInt) { clearInterval(timerInt); timerInt = null; } }

function startTimer() {
  stopTimer();
  qStart = performance.now();
  if (quiz.mode !== "blitz") return;
  const limit = quiz.blitz_seconds || 15;
  timerInt = setInterval(() => {
    const left = limit - (performance.now() - qStart) / 1000;
    $("#hud-timer").textContent = Math.max(0, left).toFixed(0);
    if (left <= 0) { stopTimer(); onTimeout(); }
  }, 100);
  $("#hud-timer").textContent = limit;
}

async function onTimeout() {
  if (answered) return;
  answered = true;
  times[qIndex] = (quiz.blitz_seconds || 15) + 1;
  const r = await post(`api/quizzes/${quiz.id}/check`,
                       { index: qIndex, chosen: null });
  verdicts[qIndex] = false;
  const card = $(".question-card");
  if (!card) return;
  card.insertAdjacentHTML("beforeend",
    `<div class="stamp time">ВРЕМЯ ВЫШЛО</div>`);
  card.querySelectorAll(".opt-btn, .text-answer input, .text-answer button")
    .forEach((x) => x.disabled = true);
  card.querySelectorAll(".opt-btn").forEach((x) => {
    if (x.dataset.val === r.answer) x.classList.add("picked");
  });
  showExplanation(card, r, false, "Время вышло. Верный ответ: ");
  card.querySelector("#q-next").disabled = false;
  streak = 0; updateHud(); renderToc();
}

function elapsedSec() {
  return +((performance.now() - qStart) / 1000).toFixed(2);
}

function showExplanation(card, r, correct, prefix = "") {
  const ex = card.querySelector(".q-explain");
  ex.classList.remove("hidden");
  ex.innerHTML =
    `<div class="verdict ${correct ? "ok" : "no"}">${prefix}${correct
      ? "Верно!" : `правильный ответ: «${r.answer}»`}</div>` +
    (r.explanation ? `<div>${r.explanation}</div>` : "");
}

function rateRow(card, i) {
  const row = document.createElement("div");
  row.className = "rate-row";
  row.innerHTML = `<span class="rate-hint">оцените вопрос:</span>
    <button class="rate-btn" data-r="1" title="хороший вопрос">👍</button>
    <button class="rate-btn" data-r="-1" title="плохой вопрос">👎</button>`;
  row.querySelectorAll(".rate-btn").forEach((b) =>
    b.addEventListener("click", async () => {
      row.querySelectorAll(".rate-btn").forEach((x) => x.classList.remove("on"));
      b.classList.add("on");
      try {
        await post(`api/quizzes/${quiz.id}/questions/${i}/rate`,
                   { rating: +b.dataset.r });
      } catch {}
    }));
  return row;
}

function addPointsFor(correct, elapsed) {
  if (!correct) { streak = 0; updateHud(); return; }
  streak += 1;
  let pts = 100 * Math.min(streak, 5);
  if (quiz.mode === "blitz" && elapsed != null)
    pts += Math.round(50 * Math.max(0, 1 - elapsed / (quiz.blitz_seconds || 15)));
  points += pts;
  updateHud();
}

function renderQuestion() {
  const q = quiz.questions[qIndex];
  answered = false;
  renderToc();
  const box = $("#question-box");
  const card = document.createElement("div");
  card.className = "question-card";
  const flagged = q.flagged ? `<span class="q-flag">⚑ помечен плохим</span>` : "";
  card.innerHTML = `
    <div class="q-tags">
      <span class="q-tag format">${FMT_LABEL[q.format] || q.qtype}</span>
      <span class="q-tag">факт: ${q.qtype}</span>
      <span class="q-tag">сложность ${"★".repeat(q.difficulty)}</span>
      ${q.source ? (q.source_url
        ? `<a class="q-tag src-link" href="${esc(q.source_url)}" target="_blank" rel="noopener" title="${esc(q.excerpt || q.source)}">источник: ${esc(q.source)}</a>`
        : `<span class="q-tag">${esc(q.source)}</span>`) : ""}
      ${flagged}
    </div>
    <div class="q-text">${q.question}</div>
    ${quiz.image ? `<div class="q-image">
      <button class="btn small q-image-btn">Показать иллюстрацию</button>
      <div class="q-image-box hidden"></div>
    </div>` : ""}
    <div class="opts"></div>
    <div class="text-answer hidden">
      <input type="text" id="text-answer" placeholder="Впишите ответ…" autocomplete="off">
      <button class="btn primary" id="text-submit">Ответить</button>
    </div>
    <div class="q-explain hidden"></div>
    <div class="q-nav"><button class="btn primary" id="q-next" disabled>
      ${qIndex + 1 === quiz.questions.length ? "К последней полосе" : "Далее"}</button></div>`;

  const imgBtn = card.querySelector(".q-image-btn");
  if (imgBtn) imgBtn.addEventListener("click", () => {
    const box = card.querySelector(".q-image-box");
    box.classList.remove("hidden");
    box.appendChild(imgWithRetry(quiz.image, quiz.title));
    imgBtn.classList.add("hidden");
  });

  const opts = card.querySelector(".opts");
  const markAnswered = async (chosen, btn) => {
    if (answered) return;
    answered = true;
    times[qIndex] = elapsedSec();
    stopTimer();
    answers[qIndex] = chosen;
    const r = await post(`api/quizzes/${quiz.id}/check`,
                         { index: qIndex, chosen });
    verdicts[qIndex] = r.correct;
    opts.querySelectorAll(".opt-btn").forEach((x) => {
      x.disabled = true;
      if (x.dataset.val === r.answer) x.classList.add("picked");
    });
    if (btn) btn.classList.add(r.correct ? "picked" : "");
    card.insertAdjacentHTML("beforeend",
      `<div class="stamp ${r.correct ? "ok" : "no"}">${r.correct ? "ВЕРНО" : "НЕВЕРНО"}</div>`);
    showExplanation(card, r, r.correct);
    card.querySelector(".q-explain").appendChild(rateRow(card, qIndex));
    card.querySelector("#q-next").disabled = false;
    addPointsFor(r.correct, times[qIndex]);
    renderToc();
  };

  if (q.format === "text") {
    opts.classList.add("hidden");
    const ta = card.querySelector(".text-answer");
    ta.classList.remove("hidden");
    const submit = () => markAnswered($("#text-answer").value.trim(), null);
    card.querySelector("#text-submit").addEventListener("click", submit);
    card.querySelector("#text-answer").addEventListener("keydown", (e) => {
      if (e.key === "Enter") submit();
    });
  } else {
    q.options.forEach((opt, i) => {
      const b = document.createElement("button");
      b.className = "opt-btn";
      b.dataset.val = opt;
      b.innerHTML = `<span class="letter">${LETTERS[i] || i + 1}</span><span>${opt}</span>`;
      b.addEventListener("click", () => markAnswered(opt, b));
      opts.appendChild(b);
    });
    if (q.format === "bool") opts.style.gridTemplateColumns = "1fr 1fr";
  }

  card.querySelector("#q-next").addEventListener("click", () => {
    if (qIndex + 1 === quiz.questions.length) finishQuiz();
    else { qIndex += 1; renderQuestion(); }
  });
  box.innerHTML = "";
  box.appendChild(card);
  startTimer();
}

/* лайфлайны */
$("#life-fifty").addEventListener("click", async () => {
  if (!quiz || answered || life.fifty >= 1) return;
  const q = quiz.questions[qIndex];
  if (q.format !== "choice") return;
  try {
    const r = await post(`api/quizzes/${quiz.id}/lifeline/fifty`,
                         { index: qIndex });
    document.querySelectorAll(".opt-btn").forEach((x) => {
      if (!r.options.includes(x.dataset.val)) {
        x.disabled = true; x.classList.add("cut");
      }
    });
    life.fifty += 1;
    $("#life-fifty").disabled = true;
    $("#life-fifty").textContent = "50/50 — использован";
  } catch (e) { alert(e.message); }
});
$("#life-skip").addEventListener("click", () => {
  if (!quiz || answered || life.skip >= 2) return;
  life.skip += 1;
  skips.push(qIndex);
  times[qIndex] = elapsedSec();
  $("#life-skip").textContent = `Пропуск ×${2 - life.skip}`;
  if (life.skip >= 2) $("#life-skip").disabled = true;
  if (qIndex + 1 === quiz.questions.length) finishQuiz();
  else { qIndex += 1; renderQuestion(); }
});

async function finishQuiz() {
  stopTimer();
  const res = await post(`api/quizzes/${quiz.id}/submit`, {
    answers, times, skips,
    lifelines: { fifty: life.fifty, skip: life.skip },
  });
  $("#quiz-play").classList.add("hidden");
  $("#quiz-edit").classList.add("hidden");
  const box = $("#quiz-result");
  box.classList.remove("hidden");
  const acc = Math.round(res.accuracy * 100);
  const head = acc >= 75 ? "Блестящий результат!" :
               acc >= 40 ? "Приличный отчёт" : "Трудный выпуск";
  box.innerHTML = `
    <div class="front-page">
      <div class="fp-kicker">Последняя полоса · ${res.mode === "blitz" ? "блиц" : "обычная викторина"}</div>
      <div class="fp-headline">${head}</div>
      <div class="fp-sub">«${quiz.title}» — верно ${res.score} из ${res.total}</div>
      <div class="fp-rule"></div>
      <div class="fp-stats">
        <div class="fp-stat"><div class="v">${res.points}</div><div class="l">очков</div></div>
        <div class="fp-stat"><div class="v">${acc}%</div><div class="l">точность</div></div>
        <div class="fp-stat"><div class="v">×${res.best_combo}</div><div class="l">лучшая серия</div></div>
        <div class="fp-stat"><div class="v">${res.difficulty_level}</div><div class="l">новая сложность</div></div>
      </div>
      <div class="fp-rule"></div>
      <button class="btn primary" id="res-back">На первую полосу</button>
      <button class="btn" id="res-review-tab">К повторению ошибок</button>
      <div class="review-list" style="margin-top:20px" id="review"></div>
    </div>`;
  $("#review").innerHTML = `<h3 class="headline" style="font-size:18px">Разбор номера</h3>` +
    res.results.map((r) => `
    <div class="review-item">
      <span class="pts">+${r.points}</span>
      <div class="rq">${r.i + 1}. ${r.question} <span class="q-tag">${r.qtype}</span></div>
      ${r.skipped ? `<div class="ra">— вопрос пропущен</div>`
        : `<div class="ra ${r.correct ? "ok" : "no"}">${r.correct ? "✓" : "✗"} ваш ответ: ${r.chosen ?? "—"}</div>`}
      ${!r.correct && !r.skipped ? `<div class="ra ok">правильно: ${r.answer}</div>` : ""}
      ${r.explanation ? `<div class="exp">${r.explanation}</div>` : ""}
    </div>`).join("");
  $("#res-back").addEventListener("click", () => { showTab("topics"); loadTopics(); });
  $("#res-review-tab").addEventListener("click", () => { showTab("review"); loadReview(); });
  updateReviewBadge();
  quiz = null;
}

/* ---------- редактор ---------- */
async function refreshEditor() {
  quiz = await api(`api/quizzes/${quiz.id}?editor=1`);
  renderEditor();
}

$("#quiz-edit-toggle").addEventListener("click", async () => {
  if (!quiz) return;
  editing = !editing;
  $("#quiz-edit").classList.toggle("hidden", !editing);
  $("#quiz-play").classList.toggle("hidden", editing);
  $("#quiz-edit-toggle").textContent = editing ? "К вопросам" : "Править выпуск";
  if (editing) {
    stopTimer();
    await refreshEditor();
  }
  else { qIndex = Math.min(qIndex, quiz.questions.length - 1); renderQuestion(); }
});

let editIdx = -1;
const STATUS_ORDER = ["draft", "in_review", "ready"];
const STATUS_TXT = { draft: "черновик", in_review: "на проверке",
                     ready: "готов к публикации" };

async function setQuizStatus(st) {
  try {
    quiz = await post(`api/quizzes/${quiz.id}/status`, { status: st });
    const badge = $("#quiz-status");
    badge.textContent = quiz.status_label || STATUS_TXT[st];
    badge.className = "badge status-badge st-" + st;
    await refreshEditor();
  } catch (e) { alert(e.message); }
}

function statusBar() {
  return `<div class="edit-status">
    <span class="edit-status-label">Готовность к публикации:</span>
    ${STATUS_ORDER.map((s) =>
      `<button class="chip ${quiz.status === s ? "on" : ""}" data-st="${s}">${STATUS_TXT[s]}</button>`).join("")}
  </div>`;
}

function renderEditor() {
  const box = $("#quiz-edit");
  box.innerHTML = `<div class="edit-list">
    <h3 class="headline" style="font-size:18px">Правка выпуска «${esc(quiz.title)}»</h3>
    ${statusBar()}
    ${quiz.questions.map((q) => editIdx === q.i ? editForm(q) : `
      <div class="edit-item" data-i="${q.i}">
        <div class="eq">
          ${q.i + 1}. ${esc(q.question)}
          <div class="eq-type">${FMT_LABEL[q.format] || q.qtype} · ${esc(q.qtype)}${q.flagged ? " · ⚑ плохой" : ""}</div>
          ${q.source ? `<div class="eq-src">${q.source_url
            ? `<a href="${esc(q.source_url)}" target="_blank" rel="noopener">${esc(q.source)}</a>`
            : esc(q.source)}${q.excerpt ? ` — <span title="${esc(q.excerpt)}">фрагмент-основание</span>` : ""}</div>` : ""}
        </div>
        <div class="edit-actions">
          <button class="btn small" data-act="edit">править</button>
          <button class="btn small" data-act="regen">перегенерировать</button>
          <button class="btn small" data-act="flag">плохой</button>
          <button class="btn small danger" data-act="del">убрать</button>
        </div>
      </div>`).join("")}
    <div class="add-form">
      <h3 class="headline" style="font-size:15px">Свой вопрос</h3>
      <input type="text" id="add-q" placeholder="Текст вопроса">
      <div class="cols">
        <input type="text" id="add-a" placeholder="Верный ответ">
        <select id="add-type">
          <option value="факт">выбор из вариантов</option>
          <option value="верно/неверно">верно/неверно</option>
          <option value="текст">свободный ввод</option>
        </select>
      </div>
      <input type="text" id="add-d" placeholder="Неверные варианты через запятую (для выбора)">
      <button class="btn" id="add-btn">Добавить в выпуск</button>
    </div>
  </div>`;
  box.querySelectorAll("[data-st]").forEach((b) =>
    b.addEventListener("click", () => setQuizStatus(b.dataset.st)));
  box.querySelectorAll(".edit-item").forEach((row) => {
    const i = +row.dataset.i;
    row.querySelector('[data-act="del"]').addEventListener("click", async () => {
      try { await del(`api/quizzes/${quiz.id}/questions/${i}`);
            answers = new Array(quiz.questions.length).fill(null);
            await refreshEditor(); } catch (e) { alert(e.message); }
    });
    row.querySelector('[data-act="flag"]').addEventListener("click", async () => {
      try { await post(`api/quizzes/${quiz.id}/questions/${i}/flag`);
            await refreshEditor(); } catch (e) { alert(e.message); }
    });
    row.querySelector('[data-act="edit"]').addEventListener("click", () => {
      editIdx = i; renderEditor();
    });
    row.querySelector('[data-act="regen"]').addEventListener("click", async (e) => {
      e.target.disabled = true; e.target.textContent = "верстаем…";
      try { await post(`api/quizzes/${quiz.id}/questions/${i}/regenerate`);
            await refreshEditor(); } catch (e2) { alert(e2.message); renderEditor(); }
    });
  });
  const ef = box.querySelector("#edit-form");
  if (ef) {
    ef.querySelector('[data-act="cancel"]').addEventListener("click", () => {
      editIdx = -1; renderEditor();
    });
    ef.querySelector('[data-act="save"]').addEventListener("click", async () => {
      const body = {
        question: ef.querySelector("#ef-q").value.trim(),
        answer: ef.querySelector("#ef-a").value.trim(),
        explanation: ef.querySelector("#ef-ex").value.trim(),
        distractors: ef.querySelector("#ef-d").value.split(",")
          .map((s) => s.trim()).filter(Boolean),
      };
      try {
        await post(`api/quizzes/${quiz.id}/questions/${editIdx}`, body);
        editIdx = -1;
        answers = new Array(quiz.questions.length).fill(null);
        await refreshEditor();
      } catch (e) { alert(e.message); }
    });
  }
  $("#add-btn").addEventListener("click", async () => {
    const body = {
      question: $("#add-q").value.trim(), answer: $("#add-a").value.trim(),
      qtype: $("#add-type").value,
      distractors: $("#add-d").value.split(",").map((s) => s.trim()).filter(Boolean),
    };
    try {
      await post(`api/quizzes/${quiz.id}/questions`, body);
      answers.push(null); times.push(null);
      await refreshEditor();
    } catch (e) { alert(e.message); }
  });
}

function editForm(q) {
  return `<div class="edit-item edit-form" id="edit-form" data-i="${q.i}">
    <div class="eq">Правка вопроса ${q.i + 1}</div>
    <input type="text" id="ef-q" value="${esc(q.question)}">
    <div class="cols">
      <input type="text" id="ef-a" value="${esc(q.answer || "")}" placeholder="Верный ответ">
      <input type="text" id="ef-d" value="${esc((q.distractors || []).join(", "))}" placeholder="Неверные варианты через запятую">
    </div>
    <input type="text" id="ef-ex" value="${esc(q.explanation || "")}" placeholder="Пояснение / фрагмент-основание">
    <div class="edit-actions">
      <button class="btn small primary" data-act="save">сохранить</button>
      <button class="btn small" data-act="cancel">отмена</button>
    </div>
  </div>`;
}

/* ---------- повторение ошибок ---------- */
async function updateReviewBadge() {
  try {
    const d = await api("api/review");
    const b = $("#review-badge");
    b.textContent = d.due;
    b.classList.toggle("hidden", !d.due);
  } catch {}
}

async function loadReview() {
  const d = await api("api/review");
  $("#review-summary").textContent =
    `карточек всего: ${d.total} · к повторению сейчас: ${d.due}` +
    (d.next_due_ts ? ` · следующая: ${fmtDT(d.next_due_ts)}` : "");
  const box = $("#review-box");
  if (!d.cards.length) {
    box.innerHTML = "<p class='hint'>На сегодня всё повторено — чистая полоса.</p>";
    return;
  }
  renderCard(d.cards[0]);
}

async function renderCard(card) {
  const box = $("#review-box");
  const el = document.createElement("div");
  el.className = "question-card";
  el.innerHTML = `
    <div class="q-tags">
      <span class="q-tag format">${FMT_LABEL[card.format] || card.qtype}</span>
      <span class="q-tag">${card.qtype}</span>
      ${card.source ? `<span class="q-tag">${card.source}</span>` : ""}
      <span class="q-tag">интервал ${fmtInterval(card.interval_days)}</span>
    </div>
    <div class="q-text">${card.question}</div>
    <div class="opts"></div>
    <div class="text-answer hidden">
      <input type="text" id="text-answer" placeholder="Впишите ответ…" autocomplete="off">
      <button class="btn primary" id="text-submit">Ответить</button>
    </div>
    <div class="q-explain hidden"></div>`;
  const opts = el.querySelector(".opts");
  let done = false;
  const answer = async (chosen, btn) => {
    if (done) return;
    done = true;
    const r = await post(`api/review/${card.id}/answer`, { chosen });
    opts.querySelectorAll(".opt-btn").forEach((x) => {
      x.disabled = true;
      if (x.dataset.val === r.answer) x.classList.add("picked");
    });
    el.insertAdjacentHTML("beforeend",
      `<div class="stamp ${r.correct ? "ok" : "no"}">${r.correct ? "ВЕРНО" : "НЕВЕРНО"}</div>`);
    const ex = el.querySelector(".q-explain");
    ex.classList.remove("hidden");
    ex.innerHTML =
      `<div class="verdict ${r.correct ? "ok" : "no"}">${r.correct
        ? "Верно!" : `правильный ответ: «${r.answer}»`}
        — следующий показ через ${fmtInterval(r.interval_days)}</div>` +
      (r.explanation ? `<div>${r.explanation}</div>` : "") +
      `<div><button class="btn small" id="card-next">Дальше (осталось ${r.remaining_due})</button></div>`;
    ex.querySelector("#card-next").addEventListener("click", () => {
      loadReview(); updateReviewBadge();
    });
    updateReviewBadge();
  };
  if (card.format === "text") {
    const ta = el.querySelector(".text-answer");
    ta.classList.remove("hidden");
    const submit = () => answer(el.querySelector("#text-answer").value.trim());
    el.querySelector("#text-submit").addEventListener("click", submit);
    el.querySelector("#text-answer").addEventListener("keydown", (e) => {
      if (e.key === "Enter") submit();
    });
  } else {
    card.options.forEach((opt, i) => {
      const b = document.createElement("button");
      b.className = "opt-btn";
      b.dataset.val = opt;
      b.innerHTML = `<span class="letter">${LETTERS[i] || i + 1}</span><span>${opt}</span>`;
      b.addEventListener("click", () => answer(opt, b));
      opts.appendChild(b);
    });
  }
  box.innerHTML = "";
  box.appendChild(el);
}

/* ---------- история ---------- */
async function showReview(id, title = "") {
  const r = await api(`api/quizzes/${id}/result`);
  $("#history-detail").innerHTML = `
    <h3 class="headline" style="margin:14px 0 10px;font-size:18px">Разбор «${title}» — ${r.score}/${r.total}${r.points ? `, ${r.points} очк.` : ""}</h3>` +
    r.results.map((x) => `
      <div class="review-item">
        ${x.points ? `<span class="pts">+${x.points}</span>` : ""}
        <div class="rq">${x.i + 1}. ${x.question}</div>
        <div class="ra ${x.correct ? "ok" : "no"}">${x.correct ? "✓" : "✗"} ваш ответ: ${x.chosen ?? "—"}</div>
        ${x.correct ? "" : `<div class="ra ok">правильно: ${x.answer}</div>`}
        ${x.explanation ? `<div class="exp">${x.explanation}</div>` : ""}
      </div>`).join("");
  $("#history-detail").scrollIntoView({ behavior: "smooth" });
}

async function loadHistory() {
  const data = await api("api/history");
  const list = $("#history-list");
  $("#history-detail").innerHTML = "";
  if (!data.quizzes.length) {
    list.innerHTML = "<p class='hint'>Архив пуст.</p>";
    return;
  }
  list.innerHTML = "";
  for (const q of data.quizzes) {
    const row = document.createElement("div");
    row.className = "hist-card";
    const score = q.last === null ? "—" : `${Math.round(q.last * 100)}%`;
    const cls = q.last === null ? "" : q.last >= 0.6 ? "good" : "bad";
    const tags = [
      `<span class="gen-tag">${GEN_LABEL[q.generator] || q.generator}</span>`,
      q.preset_label ? `<span class="gen-tag preset">${q.preset_label}</span>` : "",
      q.kind === "daily" ? `<span class="gen-tag daily">выпуск дня</span>` : "",
      q.mode === "blitz" ? `<span class="gen-tag blitz">блиц</span>` : "",
      `<span class="gen-tag st-${q.status || "draft"}">${q.status_label || "черновик"}</span>`,
    ].join("");
    row.innerHTML = `
      <div class="hist-title">${q.title}</div>
      ${tags}
      <span class="hist-meta">${q.questions} вопр. · ${fmtDT(q.created_ts)} · попыток: ${q.attempts}</span>
      <span class="hist-score ${cls}">${score}</span>
      <button class="btn small" data-act="again">ещё раз</button>
      ${q.attempts ? '<button class="btn small" data-act="review">разбор</button>' : ""}`;
    row.querySelector('[data-act="again"]').addEventListener("click", async (e) => {
      e.target.disabled = true;
      const q2 = await api(`api/quizzes/${q.id}`);
      beginQuiz(q2);
    });
    const rv = row.querySelector('[data-act="review"]');
    if (rv) rv.addEventListener("click", () => showReview(q.id, q.title));
    list.appendChild(row);
  }
}

/* ---------- сводка ---------- */
async function loadStats() {
  const d = await api("api/stats");
  const box = $("#stats-box");
  if (!d.attempts) {
    box.innerHTML = "<p class='hint'>Статистика появится после первой викторины.</p>";
    return;
  }
  const days = d.days.slice(-14);
  const maxA = Math.max(...days.map((x) => x.attempts), 1);
  const W = 560, H = 150, bw = Math.max(8, (W / days.length) - 6);
  const bars = days.map((x, i) => {
    const h = Math.round((x.attempts / maxA) * (H - 40));
    const xp = i * (W / days.length);
    const acc = x.total ? Math.round(100 * x.ok / x.total) : 0;
    return `<rect class="bar" x="${xp}" y="${H - 20 - h}" width="${bw}" height="${h}"/>
      <text class="axis-label" x="${xp + bw / 2}" y="${H - 6}" text-anchor="middle">${x.day.slice(5)}</text>
      <text class="axis-label" x="${xp + bw / 2}" y="${H - 26 - h}" text-anchor="middle">${x.attempts}</text>
      <title>${x.day}: ${x.attempts} викторин, ${acc}% верных, ${x.points} очк.</title>`;
  }).join("");
  box.innerHTML = `
    <div class="records">
      <div class="rec"><div class="v">${d.attempts}</div><div class="l">викторин пройдено</div></div>
      <div class="rec"><div class="v">${d.best.points}</div><div class="l">рекорд очков</div></div>
      <div class="rec"><div class="v">×${d.best.combo}</div><div class="l">лучшая серия</div></div>
      <div class="rec"><div class="v">${Math.round(d.best.accuracy * 100)}%</div><div class="l">лучшая точность</div></div>
      <div class="rec"><div class="v">${d.review.due}/${d.review.total}</div><div class="l">карточек к повтору</div></div>
    </div>
    <div class="stats-grid">
      <div class="panel chart-box">
        <h3>Активность по дням</h3>
        <svg viewBox="0 0 ${W} ${H}" role="img">${bars}</svg>
      </div>
      <div class="panel">
        <h3>Точность по типам вопросов</h3>
        <table class="w"><tr><th>Тип</th><th>точность</th><th>ответов</th></tr>
          ${d.by_type.map((t) => `<tr><td>${t.type}</td>
            <td class="num ${t.accuracy >= 0.6 ? "w-pos" : "w-neg"}">${Math.round(t.accuracy * 100)}%</td>
            <td class="num">${t.ok}/${t.n}</td></tr>`).join("")}
        </table>
      </div>
      <div class="panel full">
        <h3>Точность по темам</h3>
        <table class="w"><tr><th>Тема</th><th>точность</th><th>ответов</th></tr>
          ${d.by_topic.map((t) => `<tr><td>${t.topic}</td>
            <td class="num ${t.accuracy >= 0.6 ? "w-pos" : "w-neg"}">${Math.round(t.accuracy * 100)}%</td>
            <td class="num">${t.ok}/${t.n}</td></tr>`).join("")}
        </table>
      </div>
    </div>`;
}

/* ---------- адаптация ---------- */
function paramLabel(name) {
  if (name.startsWith("qtype:"))
    return `вес типа «${name.slice(6)}»`;
  if (name.startsWith("topic:"))
    return `интерес к «${name.slice(6).replace(/_/g, " ")}»`;
  return {
    difficulty_level: "целевая сложность",
  }[name] || name;
}

async function loadAdaptation() {
  const d = await api("api/adaptation");
  $("#sb-diff").textContent =
    `Сложность: ${d.difficulty_level} · викторин: ${d.stats.quizzes}`;
  $("#types-table").innerHTML =
    "<tr><th>Параметр</th><th>начальное</th><th>текущее</th><th>точность</th></tr>" +
    `<tr><td>целевая сложность</td><td class="num">${d.initial.difficulty_level}</td>` +
    `<td class="num w-pos">${d.difficulty_level}</td><td class="num">—</td></tr>` +
    d.types.map((t) => {
      const acc = t.n ? `${Math.round(100 * t.ok / t.n)}% (${t.ok}/${t.n})` : "—";
      const cls = t.weight > 1.01 ? "w-pos" : t.weight < 0.99 ? "w-neg" : "";
      return `<tr><td>тип «${t.type}»</td><td class="num">${d.initial["qtype:" + t.type]}</td>` +
             `<td class="num ${cls}">${t.weight}</td><td class="num">${acc}</td></tr>`;
    }).join("");
  if (d.topics.length) {
    $("#topics-empty").textContent = "";
    $("#topics-table").innerHTML =
      "<tr><th>Тема</th><th>интерес</th></tr>" +
      d.topics.map((t) =>
        `<tr><td>${t.topic.replace(/_/g, " ")}</td><td class="num ${t.interest > 0.5 ? "w-pos" : t.interest < 0.5 ? "w-neg" : ""}">${t.interest}</td></tr>`).join("");
  } else {
    $("#topics-table").innerHTML = "";
    $("#topics-empty").textContent =
      "Интересы к темам появятся после первой викторины.";
  }
  $("#journal").innerHTML = d.journal.length
    ? d.journal.map((e) =>
        `<div class="j-row"><span class="j-val">${paramLabel(e.name)}: ${e.old_value === null ? "—" : (+e.old_value).toFixed(3)} → ${(+e.new_value).toFixed(3)}</span> · <span class="j-sig">${e.signal}</span> · <span class="j-sig">${fmtDT(e.ts)}</span></div>`).join("")
    : "<p class='hint'>Журнал пуст — ответы на вопросы заполнят его.</p>";
  $("#memory-log").innerHTML = d.memory.length
    ? d.memory.map((m) =>
        `<div class="j-row"><span class="j-sig">${m.text}</span> · <span class="j-sig">${fmtDT(m.ts)}</span></div>`).join("")
    : "<p class='hint'>Пока пусто.</p>";
}

$("#ad-reset").addEventListener("click", async () => {
  if (!confirm("Сбросить сложность, веса типов и интересы к темам?")) return;
  await post("api/adaptation/reset");
  loadAdaptation();
  loadTopics();
});

$("#state-export").addEventListener("click", async () => {
  const data = await api("api/export");
  const blob = new Blob([JSON.stringify(data, null, 2)],
    { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "quiz-state.json";
  a.click();
  URL.revokeObjectURL(a.href);
  $("#state-status").textContent = "Состояние выгружено в JSON.";
});
$("#state-pick").addEventListener("click", () => $("#state-file").click());
$("#state-file").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  if (!f) return;
  let data;
  try {
    data = JSON.parse(await f.text());
  } catch (err) {
    $("#state-status").textContent = "Файл не читается: " + err.message;
    return;
  }
  if (!confirm(`Импортировать состояние из «${f.name}»? ` +
               "Текущие данные будут заменены.")) return;
  try {
    const r = await post("api/import", data);
    const total = Object.values(r.imported || {})
      .reduce((a, b) => a + b, 0);
    $("#state-status").textContent =
      `Состояние восстановлено: ${total} записей.`;
    loadAdaptation(); loadTopics(); updateReviewBadge();
  } catch (err) {
    $("#state-status").textContent = "Не удалось импортировать: " + err.message;
  }
});

/* ---------- init ---------- */
loadHealth();
loadTopics();
loadProfile();
updateReviewBadge();
// глубокие ссылки: ?tab=topics|quiz|history|adaptation|review|stats,
// ?quiz=<id>&i=<n>&choose=<вариант> — прохождение вопроса,
// ?review=<id> — разбор завершённой викторины в истории.
{
  const qp = new URLSearchParams(location.search);
  const tab = qp.get("tab");
  const reviewId = +(qp.get("review") || 0);
  if (reviewId) {
    showTab("history");
    loadHistory().then(() => showReview(reviewId));
  } else if (tab) {
    document.querySelector(`.tab[data-tab="${tab}"]`)?.click();
  }
  const qid = +(qp.get("quiz") || 0);
  if (qid) {
    api(`api/quizzes/${qid}`).then(async (q) => {
      beginQuiz(q);
      qIndex = +(qp.get("i") || 0);
      renderQuestion();
      const choose = qp.get("choose");
      if (choose) {
        const btns = [...document.querySelectorAll(".opt-btn")];
        (btns.find((b) => b.dataset.val === choose) || btns[0])?.click();
      }
    }).catch(() => {});
  }
}
