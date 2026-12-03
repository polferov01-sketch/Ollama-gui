"use strict";
/* Интерфейс автономного помощника. Зависит от md.js (рендер Markdown). */
const $ = s => document.querySelector(s);
const { esc, render } = MD;
const enc = encodeURIComponent;

let LIM = 200, dq = "", dfv = "", MS = {}, chats = [], cur = null, chat = null, sel = new Set(), docs = [], busy = false, ab = null, tm = null,
  DEFS = {}, projects = [], activeProject = null, docsKey = "", docLimit = 150, nmsgs = 0, selChain = Promise.resolve(),
  dbDocId = null, dbDetail = null, dbTextNext = null, dbChunkNext = null, dbTab = "text", glossaryRows = [], manualRows = [], analysisTimer = null, analysisResultText = "";
const DOC_PAGE = 150;

/* ───────────── служебное ───────────── */
async function api(p, m = "GET", b) {
  const r = await fetch("/api/" + p, {
    method: m,
    headers: b === undefined ? undefined : { "Content-Type": "application/json" },
    body: b === undefined ? undefined : JSON.stringify(b)
  });
  let j = null;
  try { j = await r.json(); } catch (_) { /* пустой/не-JSON ответ */ }
  if (!r.ok) throw new Error((j && j.error) || ("Ошибка сервера (HTTP " + r.status + ")"));
  return j;
}

function toast(msg, kind) {
  const el = document.createElement("div");
  el.className = "tst" + (kind === "err" ? " err" : "");
  el.textContent = msg;
  $("#toast").append(el);
  setTimeout(() => el.remove(), kind === "err" ? 8000 : 3500);
}
const fail = e => toast(e && e.message ? e.message : String(e), "err");
/* Обёртка обработчиков: любая ошибка показывается пользователю, а не теряется в консоли. */
const guard = fn => async (...a) => { try { return await fn(...a); } catch (e) { fail(e); } };

async function copyText(t) {
  try { await navigator.clipboard.writeText(t); }
  catch (_) {
    const ta = document.createElement("textarea");
    ta.value = t; ta.style.cssText = "position:fixed;opacity:0";
    document.body.append(ta); ta.select(); document.execCommand("copy"); ta.remove();
  }
}

function fit() {
  const e = $("#inp");
  if (!e.value) { e.style.height = ""; return; }   // пустое поле: высота по CSS (scrollHeight пустого поля включает перенос placeholder)
  e.style.height = "auto";
  e.style.height = Math.min(e.scrollHeight, 180) + "px";
}

function setBusy(v) {
  busy = v;
  $("#send").textContent = v ? "Стоп" : "Отправить";
  $("#msgs").setAttribute("aria-busy", v ? "true" : "false");
}
const notBusy = () => { if (busy) { toast("Дождитесь завершения ответа или нажмите «Стоп»."); return false; } return true; };

/* ───────────── сообщения ───────────── */
function splitThink(m) {
  let c = m.content || "", t = m.thinking || "";
  const x = c.match(/<think>([\s\S]*?)(<\/think>|$)/);
  if (x) { t += x[1]; c = c.replace(x[0], ""); }
  return [t.trim(), c.trim()];
}
function parseSources(m) {
  let sr = m.sources || [];
  if (typeof sr === "string") { try { sr = JSON.parse(sr || "[]"); } catch (_) { sr = []; } }
  return Array.isArray(sr) ? sr : [];
}

const VN = { supported: "Подтверждено", partial: "Частично подтверждено", mixed: "Есть неподтверждённые тезисы", unsupported: "Не подтверждено",
  no_sources: "Источники не найдены", not_checked: "Не проверено", error: "Ошибка проверки" };
const vcls = s => s === "supported" ? "ok" : (s === "unsupported" || s === "error" || s === "mixed") ? "no" : s === "partial" ? "wn" : "dim";

function srcHtml(s, i) {
  const name = s.doc
    ? `<a href="#" data-open="${s.doc}:${s.page || ""}" title="Открыть документ${s.page ? " на этой странице" : ""}">${esc(s.name)}</a>`
    : esc(s.name);
  const lex = s.lex >= 5 ? " · по номеру страницы" : s.lex >= 0.5 ? " · точное совпадение терминов" : "";
  const edge = s.edge === "start" ? " · начало документа" : s.edge === "end" ? " · конец документа" : s.edge === "both" ? " · начало/конец документа" : "";
  const kind = s.manual ? " · РУЧНОЕ ЗНАНИЕ · ПРИОРИТЕТ" : s.analysis ? " · полный анализ" : " · документное знание";
  return `<div><b>[${i + 1}] ${name}${s.page ? ", стр. " + s.page : ""}</b>${kind}${s.heading ? " · " + esc(s.heading) : ""}${s.nb ? " · соседний фрагмент" : ""}${edge}` +
    `${s.full ? " · документ целиком" : ""}${s.score != null ? " · сходство " + s.score.toFixed(2) : ""}${lex}<br>` +
    `<small class="dim">${esc((s.text || "").slice(0, 300))}${(s.text || "").length > 300 ? "…" : ""}</small></div>`;
}

function verHtml(v) {
  let h = `<div>${esc(v.summary || "")}</div>`;
  if (v.counts) h += `<div class="dim">Тезисов: подтверждено ${v.counts.supported}, частично ${v.counts.partial}, не подтверждено ${v.counts.unsupported}</div>`;
  (v.claims || []).forEach(x => {
    h += `<div><b class="${vcls(x.status)}">${VN[x.status] || x.status}</b> — ${esc(x.claim)}<br><small class="dim">${esc(x.evidence || "")}` +
      `${x.quote_valid && x.quote ? " · цитата: «" + esc(x.quote) + "»" : ""}${x.sources && x.sources.length ? " · источники " + x.sources.map(i => "[" + i + "]").join(", ") : ""}` +
      `${x.conflict ? " · обнаружено противоречие" : ""}</small></div>`;
  });
  if (v.verification_note) h += `<div><small class="dim">${esc(v.verification_note)}</small></div>`;
  return h;
}

const SKELETON = '<div data-p="warn"></div>' +
  '<details data-p="think" hidden><summary>Размышления</summary><div class="th"></div></details>' +
  '<div data-p="body" class="body"></div>' +
  '<details data-p="src" class="sr" hidden><summary></summary><div class="sbody"></div></details>' +
  '<details data-p="ver" class="sr" hidden><summary></summary><div class="vbody"></div></details>' +
  '<div data-p="foot" class="foot"></div><div data-p="act" class="act"></div>';

/* Пузырь собирается из независимых частей и обновляет только изменившиеся: раскрытые <details> и выделение текста
   не сбрасываются при каждом токене (раньше innerHTML заменялся целиком на каждом кадре). */
function parts(d) {
  if (d._p) return d._p;
  d.innerHTML = SKELETON; d._h = {}; d._p = {};
  d.querySelectorAll("[data-p]").forEach(e => { d._p[e.dataset.p] = e; });
  return d._p;
}
function setHtml(d, el, key, html) {
  if (d._h[key] !== html) { d._h[key] = html; el.innerHTML = html; }
}

function paint(d, m) {
  if (m.role === "user") { d.textContent = m.content; return; }
  const P = parts(d), [t, c] = splitThink(m), sr = parseSources(m), st = m.stats || {};
  m._el = d; if (m.id) MS[m.id] = m;
  d.setAttribute("aria-busy", m.live ? "true" : "false");

  // уведомления: предупреждения, ошибки, остановка
  const warns = (st.warnings && st.warnings.length) ? st.warnings : (m.warns || []);
  const errs = st.error ? [st.error] : (m.errors || []);
  let notes = warns.map(w => `<div class="notice">⚠ ${esc(w)}</div>`).join("") + errs.map(e => `<div class="notice err">⚠ ${esc(e)}</div>`).join("");
  if (st.stopped) notes += '<div class="notice">Генерация остановлена — сохранена уже полученная часть ответа.</div>';
  setHtml(d, P.warn, "warn", notes);

  // размышления
  if (t) {
    if (P.think.hidden) { P.think.hidden = false; if (m.live && !c) P.think.open = true; }
    if (m.live && c && !d._thinkClosed) { P.think.open = false; d._thinkClosed = true; }
    setHtml(d, P.think.querySelector(".th"), "th", esc(t));
  } else P.think.hidden = true;

  // тело ответа
  setHtml(d, P.body, "body", c ? render(c) : (m.live ? "…" : ""));

  // источники
  if (sr.length) {
    P.src.hidden = false;
    P.src.querySelector("summary").textContent = `Источники (${sr.length})`;
    setHtml(d, P.src.querySelector(".sbody"), "sb", sr.map(srcHtml).join(""));
  } else P.src.hidden = true;

  // проверка по первоисточникам (идёт в фоне)
  const v = st.verification, vs = P.ver.querySelector("summary");
  if (st.verifying && !v) {
    P.ver.hidden = false; P.ver.open = false;
    setHtml(d, vs, "vs", '<span class="spin"></span>Проверка по первоисточникам · выполняется в фоне…');
    setHtml(d, P.ver.querySelector(".vbody"), "vb", "");
  } else if (v) {
    if (P.ver.hidden) { P.ver.hidden = false; P.ver.open = ["partial", "mixed", "unsupported", "error"].includes(v.status); }
    setHtml(d, vs, "vs", `Проверка по первоисточникам · <b class="${vcls(v.status)}">${VN[v.status] || "Проверка"}</b>`);
    setHtml(d, P.ver.querySelector(".vbody"), "vb", verHtml(v));
  } else P.ver.hidden = true;

  // статистика
  let f = "";
  if (st.tps) {
    const pct = st.prompt != null && st.ctx ? Math.round(st.prompt / st.ctx * 100) : null;
    f = `${st.n} ток. ответа · ${st.tps} ток/с` +
      (pct != null ? ` · контекст запроса ${st.prompt}/${st.ctx} (<span class="${pct >= 90 ? "wn" : ""}">${pct}%</span>)` : "") +
      (st.ttft != null ? ` · поиск ${st.ctx_s} с · до первого токена ${st.ttft} с` : "") +
      (st.rq ? ` · запрос поиска: «${esc(st.rq)}»` : "") +
      (st.bud ? ` · бюджет контекста: ${String(st.bud.cpt).replace(".", ",")} симв./ток. (${st.bud.n ? "по замерам: " + st.bud.n : "оценка, замеров ещё нет"}), резерв под ответ ${st.bud.res} ток.` : "") +
      (st.rr ? (st.rr.ok ? ` · reranker${st.rr.dev ? " " + esc(st.rr.dev) : ""}${st.rr.dtype ? " " + esc(st.rr.dtype) : ""}: ${st.rr.n} фрагм. за ${Math.round(st.rr.ms || 0)} мс`
        : ` · <span class="wn">reranker не применён${st.rr.err ? ": " + esc(st.rr.err) : ""}</span>`) : "") + (st.think_note ? ` · ⚠ ${esc(st.think_note)}` : "");
  }
  setHtml(d, P.foot, "foot", f ? `<small class="dim">${f}</small>` : "");

  // действия
  const act = (m.id && !m.live && c)
    ? `<button class="sv" data-copymsg="${m.id}">Копировать</button><button class="sv" data-save="${m.id}">В базу знаний</button>` +
      `<button class="sv ${m.rating == 1 ? "on" : ""}" data-rate="1:${m.id}">Верно</button><button class="sv ${m.rating == -1 ? "on" : ""}" data-rate="-1:${m.id}">Неверно</button>`
    : "";
  setHtml(d, P.act, "act", act);
}

const nearBottom = () => { const b = $("#msgs"); return b.scrollHeight - b.scrollTop - b.clientHeight < 140; };
const stick = () => { $("#msgs").scrollTop = 1e9; };

let paintTimer = 0, paintJob = null;
function schedulePaint(el, m) {
  paintJob = [el, m];
  if (paintTimer) return;
  paintTimer = setTimeout(() => {
    paintTimer = 0;
    const keep = nearBottom(), [e, mm] = paintJob;
    paint(e, mm);
    if (keep) stick();
  }, 80);
}
function flushPaint(el, m) {
  if (paintTimer) { clearTimeout(paintTimer); paintTimer = 0; }
  const keep = nearBottom(); paint(el, m); if (keep) stick();
}
function bubble(m) {
  const d = document.createElement("div");
  d.className = "m " + (m.role === "user" ? "u" : "a");
  paint(d, m); $("#msgs").append(d); stick();
  return d;
}

/* Опрос результата фоновой проверки ответа. */
function watchVerify(m) {
  if (!m.id || m._watch) return;
  m._watch = true;
  let n = 0;
  const tick = async () => {
    if (!m._el || !m._el.isConnected || ++n > 300) { m._watch = false; return; }   // чат закрыли / слишком долго
    try {
      const j = await api("messages/" + m.id);
      m.stats = j.stats;
      paint(m._el, m);
    } catch (_) { /* повторим на следующем тике */ }
    if (m.stats && m.stats.verifying) setTimeout(tick, 2000); else m._watch = false;
  };
  setTimeout(tick, 1500);
}

/* ───────────── проекты и чаты ───────────── */
async function loadProjects() {
  const j = await api("projects"); projects = j.projects; activeProject = j.active_id;
  $("#project").innerHTML = projects.map(p => `<option value="${p.id}" ${p.id == activeProject ? "selected" : ""}>${esc(p.name)}</option>`).join("");
}
async function switchProject(id) {
  if (!notBusy()) { $("#project").value = activeProject; return; }
  await api("projects/active", "PUT", { id });
  activeProject = id; cur = null; chat = null; sel.clear(); docsKey = ""; $("#msgs").innerHTML = "";
  await loadProjects(); await loadChats();
  if (chats.length) await open_(chats[0].id); else await newChat();
  await loadDocs();
}
$("#project").onchange = guard(e => switchProject(+e.target.value));
$("#pnew").onclick = guard(async () => {
  if (!notBusy()) return;
  const n = prompt("Название нового проекта:"); if (!n || !n.trim()) return;
  const j = await api("projects", "POST", { name: n.trim() }); await switchProject(j.id);
});
$("#prename").onclick = guard(async () => {
  if (!notBusy()) return;
  const p = projects.find(x => x.id == activeProject); if (!p) return;
  const n = prompt("Новое название проекта:", p.name); if (!n || !n.trim()) return;
  await api("projects/" + activeProject, "PATCH", { name: n.trim() }); await loadProjects();
});
$("#pdelete").onclick = guard(async () => {
  if (!notBusy()) return;
  const p = projects.find(x => x.id == activeProject);
  if (!p || p.name == "По умолчанию") return toast("Проект «По умолчанию» нельзя удалить.");
  let mode = null;
  if (confirm(`Удалить проект «${p.name}» ВМЕСТЕ с его чатами и документами?\n\nОК — удалить всё безвозвратно.\nОтмена — предложить другой вариант.`)) mode = "purge";
  else if (confirm(`Перенести чаты и документы проекта «${p.name}» в «По умолчанию» и удалить только сам проект?`)) mode = "merge";
  if (!mode) return;
  await api(`projects/${activeProject}?mode=${mode}`, "DELETE");
  await switchProject((await api("projects")).active_id);
  toast(mode === "purge" ? "Проект удалён вместе с данными." : "Проект удалён; чаты и документы перенесены в «По умолчанию».");
});

async function loadChats() {
  chats = await api("chats");
  $("#chats").innerHTML = chats.map(c =>
    `<div class="ci ${c.id == cur ? "on" : ""}" role="listitem" tabindex="0" data-id="${c.id}"><span class="t" title="Двойной клик — переименовать">${esc(c.title)}</span>` +
    `<button class="x" data-del="${c.id}" aria-label="Удалить чат «${esc(c.title)}»" title="Удалить чат">×</button></div>`).join("");
  const c = chats.find(c => c.id == cur); $("#title").textContent = c ? c.title : "—";
}
async function open_(id) {
  const j = await api("chats/" + id);
  cur = id; chat = j.chat; sel = new Set(j.docs); nmsgs = j.msgs.length; docsKey = "";
  $("#msgs").innerHTML = "";
  j.msgs.forEach(m => {
    try { m.stats = JSON.parse(m.stats || "{}"); } catch (_) { m.stats = {}; }
    bubble(m);
    if (m.stats.verifying) watchVerify(m);
  });
  await loadChats(); renderDocs();
}
async function newChat() {
  if (!notBusy()) return;
  const { id } = await api("chats", "POST", {}); await open_(id);
  $("#side").classList.remove("show");
}
$("#newchat").onclick = guard(newChat);
$("#export").onclick = () => { if (cur) location.href = `/api/chats/${cur}/export?format=md`; };
$("#exporttxt").onclick = () => { if (cur) location.href = `/api/chats/${cur}/export?format=txt`; };
$("#bside").onclick = e => { e.stopPropagation(); $("#side").classList.toggle("show"); };
$("main").addEventListener("click", () => $("#side").classList.remove("show"));

$("#chats").onclick = guard(async e => {
  const d = e.target.closest("[data-del]");
  if (d) {
    if (!notBusy()) return;
    if (!confirm("Удалить чат?")) return;
    await api("chats/" + d.dataset.del, "DELETE"); await loadChats();
    if (+d.dataset.del == cur) { const c = chats[0]; c ? await open_(c.id) : await newChat(); }
    return;
  }
  const i = e.target.closest(".ci");
  if (i && notBusy()) { await open_(+i.dataset.id); $("#side").classList.remove("show"); }
});
$("#chats").onkeydown = guard(async e => {
  if (e.key !== "Enter" || e.target.tagName === "BUTTON") return;
  const i = e.target.closest(".ci"); if (i && notBusy()) { e.preventDefault(); await open_(+i.dataset.id); }
});
$("#chats").ondblclick = guard(async e => {
  const t = e.target.closest(".t"); if (!t) return;
  const id = +t.closest(".ci").dataset.id, c = chats.find(x => x.id == id); if (!c) return;
  const n = prompt("Название чата:", c.title); if (!n || !n.trim()) return;
  await api("chats/" + id, "PATCH", { title: n.trim() }); await loadChats();
});

/* ───────────── документы ───────────── */
async function loadDocs() {
  docs = await api("docs"); renderDocs(); renderDbDocs();
  // Если выбранный документ завершил обработку, автоматически открываем распознанный текст и его чанки.
  if ($("#dbdlg").open && dbDocId) {
    const current = docs.find(d => d.id === dbDocId);
    if (current && current.status === "ready" && (!dbDetail || dbDetail.id !== dbDocId || dbDetail.status !== "ready")) {
      selectDbDoc(dbDocId).catch(fail);
    }
  }
  clearTimeout(tm);
  if (docs.some(d => ["queued", "processing"].includes(d.status) || (d.status == "ready" && d.progress))) tm = setTimeout(guard(loadDocs), 1500);
}
const stt = d => d.status == "ready"
  ? `${d.pages} стр., ${d.chunks} фрагм.${d.ocr_pages ? `, OCR: ${d.ocr_pages}` : ""}` +
    (d.progress ? ` · <span class="ok">${esc(d.progress)}</span>` : "") + (d.error ? ` · <span class="wn">${esc(d.error)}</span>` : "")
  : d.status == "error"
    ? `<span class="no">Ошибка: ${esc(d.error || "")}</span> <a href="#" data-retry="${d.id}">повторить</a>`
    : `<span class="ok">${esc(d.progress || "в очереди")}</span>`;
const fold = d => d.ext == ".note" ? "(заметки)" : (d.orig && d.orig.includes("/") ? d.orig.slice(0, d.orig.lastIndexOf("/")) : "(без папки)");
const inFold = (d, f) => !f || fold(d) == f || (!f.startsWith("(") && fold(d).startsWith(f + "/"));
const visDocs = () => docs.filter(d => inFold(d, dfv) && (!dq || (d.name + " " + (d.orig || "")).toLowerCase().includes(dq)));

function folderOpts() {
  const c = {};
  docs.forEach(d => {
    const f = fold(d);
    if (f.startsWith("(")) { c[f] = (c[f] || 0) + 1; return; }
    let a = "";
    f.split("/").forEach(x => { a = a ? a + "/" + x : x; c[a] = (c[a] || 0) + 1; });
  });
  if (dfv && !c[dfv]) dfv = "";
  const html = `<option value="">Все папки (${docs.length})</option>` +
    Object.keys(c).sort().map(f => `<option value="${esc(f)}" ${f == dfv ? "selected" : ""}>${esc(f)} (${c[f]})</option>`).join("");
  const el = $("#dfolder");
  // Не пересобираем список, пока он открыт (иначе выпадающий список закрывается во время обработки документов)
  if (el._h !== html && document.activeElement !== el) { el._h = html; el.innerHTML = html; }
}

function renderDocs() {
  if (!chat) return;
  document.querySelectorAll("[name=sc]").forEach(r => { r.checked = r.value == chat.scope; });
  folderOpts();
  const vis = visDocs(), vs = vis.filter(d => sel.has(d.id)), shown = vis.slice(0, docLimit);
  $("#selall").checked = vis.length > 0 && vs.length == vis.length;
  $("#selcnt").textContent = `${vs.length} из ${vis.length} показано · всего отмечено ${sel.size}`;
  $("#delsel").disabled = !vs.length;
  // Список перерисовывается только если изменились данные: не мигает и не сбрасывает прокрутку при опросе
  const key = JSON.stringify([shown.map(d => [d.id, d.name, d.status, d.progress, d.error, d.pages, d.chunks, d.ocr_pages, sel.has(d.id)]), vis.length, docs.length]);
  if (key !== docsKey) {
    docsKey = key;
    const dl = $("#dl"), top = dl.scrollTop;
    dl.innerHTML = shown.length
      ? shown.map(d =>
        `<div class="d"><input type="checkbox" data-sel="${d.id}" aria-label="Отметить документ" ${sel.has(d.id) ? "checked" : ""}>` +
        `<div><b data-nm="${d.id}" title="Двойной клик — переименовать">${d.ext == ".note" ? "✎ " : ""}${esc(d.name)}</b><br>` +
        `<small class="dim">${d.orig && d.orig != d.name ? esc(d.orig) + "<br>" : ""}${stt(d)}</small></div>` +
        `<button class="x" data-rm="${d.id}" aria-label="Удалить из базы" title="Удалить из базы">×</button></div>`).join("") +
        (vis.length > shown.length ? `<button class="more" data-more="1">Показать ещё (${vis.length - shown.length})</button>` : "")
      : (docs.length ? '<p class="dim">Ничего не найдено — измените фильтр или папку.</p>'
        : '<p class="dim">База пуста. Добавьте PDF, DOCX, XLSX, TXT или изображения — текст и OCR обработаются автоматически.</p>');
    dl.scrollTop = top;
  }
  const ch = docs.filter(d => sel.has(d.id));
  $("#chips").innerHTML = `<span class="dim">${chat.scope == "all" ? `Поиск: вся база (${docs.filter(d => d.status == "ready").length})` : "Поиск: только отмеченные"}</span>` +
    ch.slice(0, 12).map(d => `<span class="chip">${esc(d.name)}${d.status == "ready" ? "" : " — " + esc(d.progress || d.status)}</span>`).join("") +
    (ch.length > 12 ? `<span class="dim">и ещё ${ch.length - 12}</span>` : "");
}
$("#dq").oninput = e => { dq = e.target.value.trim().toLowerCase(); docLimit = DOC_PAGE; renderDocs(); };
$("#dfolder").onchange = e => { dfv = e.target.value; docLimit = DOC_PAGE; renderDocs(); };

function saveSel() {
  selChain = selChain.catch(() => {}).then(async () => {
    try { await api(`chats/${cur}/docs`, "PUT", { ids: [...sel] }); }
    catch (e) { sel = new Set((await api("chats/" + cur)).docs); renderDocs(); throw e; }   // откат к серверному состоянию
    renderDocs();
  });
  return selChain;
}
$("#dl").ondblclick = guard(async e => {
  const b = e.target.closest("[data-nm]"); if (!b) return;
  const d = docs.find(x => x.id == b.dataset.nm); if (!d) return;
  const n = prompt("Новое название:", d.name);
  if (n && n.trim()) { await api("docs/" + d.id, "PATCH", { name: n.trim() }); await loadDocs(); }
});
$("#dl").onclick = guard(async e => {
  const rm = e.target.closest("[data-rm]"), rt = e.target.closest("[data-retry]"), mr = e.target.closest("[data-more]");
  if (mr) { docLimit += DOC_PAGE; docsKey = ""; renderDocs(); return; }
  if (rm) {
    if (!confirm("Удалить документ из базы? Если он сейчас обрабатывается, обработка будет прервана.")) return;
    sel.delete(+rm.dataset.rm); await api("docs/" + rm.dataset.rm, "DELETE"); await loadDocs(); return;
  }
  if (rt) { e.preventDefault(); await api(`docs/${rt.dataset.retry}/retry`, "POST", {}); await loadDocs(); }
});
$("#dl").onchange = guard(async e => {
  const t = e.target; if (!t.dataset.sel) return;
  const id = +t.dataset.sel; t.checked ? sel.add(id) : sel.delete(id);
  await saveSel();
});
document.querySelectorAll("[name=sc]").forEach(r => {
  r.onchange = guard(async () => { chat.scope = r.value; await api("chats/" + cur, "PATCH", { scope: r.value }); renderDocs(); });
});
$("#selall").onchange = guard(async e => {
  if (!cur) return;
  const v = visDocs().map(d => d.id);
  e.target.checked ? v.forEach(i => sel.add(i)) : v.forEach(i => sel.delete(i));
  await saveSel();
});
$("#delsel").onclick = guard(async () => {
  const ids = visDocs().filter(d => sel.has(d.id)).map(d => d.id); if (!ids.length) return;
  if (!confirm(`Удалить из базы отмеченные документы среди показанных: ${ids.length}? Действие необратимо.`)) return;
  const r = await api("docs/delete", "POST", { ids }); ids.forEach(i => sel.delete(i));
  $("#upl").textContent = `Удалено документов: ${r.deleted}`; await loadDocs();
});

/* ───────────── менеджер БД ───────────── */
function renderDbDocs() {
  const el = $("#dbdocs");
  if (!el) return;
  const filter = ($("#dbfilter").value || "").trim().toLowerCase();
  const list = docs.filter(d => !filter || (d.name + " " + (d.orig || "")).toLowerCase().includes(filter));
  el.innerHTML = list.length ? list.map(d => {
    const state = d.status === "ready" ? `${d.pages || 0} стр. · ${d.chunks || 0} фрагм.`
      : d.status === "error" ? `Ошибка: ${esc(d.error || "неизвестная ошибка")}` : (d.progress || "В очереди");
    return `<button type="button" class="db-doc-item ${d.id === dbDocId ? "on" : ""}" data-dbselect="${d.id}">` +
      `<b>${d.ext === ".note" ? "✎ " : ""}${esc(d.name)}</b><small>${esc(d.ext || "")} · ${esc(state)}</small></button>`;
  }).join("") : `<p class="dim db-list-empty">${docs.length ? "Документы не найдены по этому фильтру." : "База пока пуста. Добавьте документы или создайте ручное знание."}</p>`;
}

function dbTabSet(tab) {
  dbTab = tab;
  document.querySelectorAll("[data-dbtab]").forEach(b => b.classList.toggle("on", b.dataset.dbtab === tab));
  $("#dbtextpane").hidden = tab !== "text";
  $("#dbchunkpane").hidden = tab !== "chunks";
  if (dbDocId && tab === "chunks" && !$("#dbchunks").dataset.loaded) loadDbChunks(true).catch(fail);
}

async function openDbManager() {
  if (!$("#dbdlg").open) $("#dbdlg").showModal();
  await loadDocs();
  renderDbDocs();
  if (!dbDocId || !docs.some(d => d.id === dbDocId)) {
    const first = docs.find(d => d.status === "ready") || docs[0];
    if (first) await selectDbDoc(first.id);
    else clearDbDetail();
  } else {
    await selectDbDoc(dbDocId);
  }
}

function clearDbDetail() {
  dbDocId = null; dbDetail = null; dbTextNext = null; dbChunkNext = null;
  $("#dbempty").hidden = false; $("#dbdetail").hidden = true;
  $("#dbempty").innerHTML = "<b>Выберите документ</b><span class=\"dim\">Здесь появятся распознанный текст, страницы и фрагменты, по которым работает RAG.</span>";
  renderDbDocs();
}

async function selectDbDoc(id) {
  dbDocId = +id; dbDetail = await api(`docs/${dbDocId}/detail`);
  dbTextNext = null; dbChunkNext = null;
  $("#dbchunks").innerHTML = ""; delete $("#dbchunks").dataset.loaded;
  $("#dbempty").hidden = dbDetail.status === "ready";
  $("#dbdetail").hidden = dbDetail.status !== "ready";
  $("#dbdocname").textContent = dbDetail.name;
  $("#dbdocmeta").textContent = `${dbDetail.ext || ""} · ${(dbDetail.chars || 0).toLocaleString("ru-RU")} симв. · ${dbDetail.pages || 0} стр. · ${dbDetail.chunks || 0} фрагм.` +
    (dbDetail.ocr_pages ? ` · OCR: ${dbDetail.ocr_pages}` : "") +
    (dbDetail.chunk_size ? ` · чанк ${dbDetail.chunk_size}/${dbDetail.chunk_overlap || 0}` : "");
  $("#dbempty").innerHTML = dbDetail.status === "ready"
    ? "<b>Документ готов</b><span class=\"dim\">Откройте текст или фрагменты RAG.</span>"
    : `<b>${esc(dbDetail.name)}</b><span class="dim">${esc(dbDetail.progress || dbDetail.error || dbDetail.status || "Документ ещё не обработан")}</span>`;
  $("#dbtext").textContent = "";
  $("#dbtextmeta").textContent = "";
  $("#dbchunks").innerHTML = "";
  $("#dbchunkmeta").textContent = "";
  dbTabSet("text");
  if (dbDetail.status === "ready") await loadDbText(false);
  renderDbDocs();
}

async function loadDbText(append) {
  if (!dbDocId || !dbDetail || dbDetail.status !== "ready") return;
  const offset = append && dbTextNext != null ? dbTextNext : 0;
  const j = await api(`docs/${dbDocId}/text?offset=${offset}&limit=40000`);
  $("#dbtext").textContent = append ? $("#dbtext").textContent + j.text : j.text;
  dbTextNext = j.next;
  $("#dbtextmeta").textContent = `Показано ${Math.min(j.total, offset + j.text.length).toLocaleString("ru-RU")} из ${j.total.toLocaleString("ru-RU")} символов`;
  $("#dbmoretext").hidden = j.next == null;
}

async function loadDbChunks(reset) {
  if (!dbDocId) return;
  const offset = reset ? 0 : (dbChunkNext || 0);
  const j = await api(`docs/${dbDocId}/chunks?offset=${offset}&limit=24`);
  const html = j.chunks.map(c => `<article class="dbchunk"><header><b>Фрагмент ${c.number}</b><small>${c.page ? `Стр. ${c.page}` : "Без номера страницы"}${c.heading ? " · " + esc(c.heading) : ""}</small><button type="button" class="sv" data-copychunk="${c.id}">Копировать</button><button type="button" class="sv" data-save-selection="${c.id}" data-page="${c.page || ""}">Выделенное → ручное знание</button></header><pre>${esc(c.text || "")}</pre></article>`).join("");
  if (reset) $("#dbchunks").innerHTML = html;
  else $("#dbchunks").insertAdjacentHTML("beforeend", html);
  $("#dbchunks").dataset.loaded = "1";
  dbChunkNext = j.next;
  $("#dbchunkmeta").textContent = `Показано ${Math.min(j.total, offset + j.chunks.length)} из ${j.total} фрагментов`;
  $("#dbmorechunks").hidden = j.next == null;
}

$("#bdocs").onclick = guard(openDbManager);
$("#bsources").onclick = () => {
  const panel = $("#docs");
  panel.classList.toggle(innerWidth <= 800 ? "show" : "hide");
};
$("#dbfilter").oninput = renderDbDocs;
$("#dbdocs").onclick = guard(async e => {
  const b = e.target.closest("[data-dbselect]");
  if (b) await selectDbDoc(+b.dataset.dbselect);
});
document.querySelectorAll("[data-dbtab]").forEach(b => b.onclick = () => dbTabSet(b.dataset.dbtab));
$("#dbmoretext").onclick = guard(() => loadDbText(true));
$("#dbmorechunks").onclick = guard(() => loadDbChunks(false));
$("#dbchunks").onclick = guard(async e => {
  const save = e.target.closest("[data-save-selection]");
  if (save) {
    const article = save.closest(".dbchunk"), pre = article.querySelector("pre"), selection = window.getSelection();
    const selected = selection && selection.toString().trim();
    if (!selected || !pre.contains(selection.anchorNode) || !pre.contains(selection.focusNode))
      return toast("Сначала выделите нужный текст внутри этого фрагмента.", "err");
    const title = prompt("Название ручного знания:", `${dbDetail.name}${save.dataset.page ? ` · стр. ${save.dataset.page}` : ""}`);
    if (title === null) return;
    await api("manual-knowledge", "POST", {title, text:selected, source_doc_id:dbDocId, source_page:save.dataset.page ? +save.dataset.page : null, source_chunk_id:+save.dataset.saveSelection});
    selection.removeAllRanges(); toast("Выделенный текст сохранён как приоритетное ручное знание.");
    return;
  }
  const b = e.target.closest("[data-copychunk]");
  if (!b) return;
  const article = b.closest(".dbchunk");
  await copyText(article.querySelector("pre").textContent);
  b.textContent = "Скопировано";
  setTimeout(() => { b.textContent = "Копировать"; }, 1300);
});
async function refreshDocumentAnalysis() {
  if (!dbDocId) return;
  const data = await api(`docs/${dbDocId}/analysis`);
  const run = data.run;
  if (!run) {
    $("#analysis-status").textContent = "Анализ ещё не запускался.";
    $("#analysis-progressbar").style.width = "0%";
    $("#analysis-coverage").textContent = "";
    $("#analysis-result").hidden = true;
    $("#analysis-start").disabled = false;
    return;
  }
  const pct = run.total ? Math.round(100 * run.progress / run.total) : 0;
  $("#analysis-status").textContent = `${run.phase || run.status} · ${run.progress || 0}/${run.total || 0} разделов · ${pct}%` + (run.error ? ` · ${run.error}` : "");
  $("#analysis-progressbar").style.width = `${pct}%`;
  $("#analysis-coverage").innerHTML = data.sections.map(x => `<div class="analysis-section"><b>Раздел ${x.section_no}</b><span>стр. ${x.page_start || "?"}–${x.page_end || "?"}</span><em>${esc(x.status)}</em></div>`).join("");
  $("#analysis-start").disabled = run.status === "running" || run.status === "queued";
  if (run.status === "done" && run.result) {
    const r = run.result;
    analysisResultText = `# Полный анализ: ${r.document}\n\n${r.final}\n\n## Покрытие\n` + r.coverage.map(x => x.status === "no_text" ? `- Страница ${x.page_start}: текст не извлечён` : `- Раздел ${x.section}: страницы ${x.page_start}–${x.page_end} — ${x.status}`).join("\n");
    const noText = r.pages_without_text || [];
    $("#analysis-result").innerHTML = `<h3>Итоговый технический обзор</h3><p class="dim">Текстовые страницы: ${(r.pages_with_text || []).length || "не размечены"} · Без извлечённого текста: ${noText.length}${noText.length ? ` (стр. ${noText.join(", ")})` : ""}</p><pre>${esc(r.final || "")}</pre><details><summary>Результаты по разделам (${r.sections_processed})</summary>${(r.section_results || []).map(x => `<article><b>Раздел ${x.section} · стр. ${x.page_start}–${x.page_end}</b><pre>${esc(x.summary)}</pre></article>`).join("")}</details>`;
    $("#analysis-result").hidden = false;
    $("#analysis-copy").hidden = false;
  } else if (run.status === "error") {
    $("#analysis-result").hidden = true;
  }
  if (run.status !== "running" && run.status !== "queued" && analysisTimer) { clearInterval(analysisTimer); analysisTimer = null; }
}

$("#dbanalysis").onclick = guard(async () => {
  if (!dbDocId || !dbDetail || dbDetail.status !== "ready") return toast("Сначала выберите готовый документ.", "err");
  $("#analysisdlg").showModal();
  $("#analysis-title").textContent = `Полный анализ: ${dbDetail.name}`;
  await refreshDocumentAnalysis();
});
$("#analysis-start").onclick = guard(async () => {
  if (!dbDocId) return;
  await api(`docs/${dbDocId}/analysis`, "POST", {});
  $("#analysis-copy").hidden = true;
  $("#analysis-result").hidden = true;
  await refreshDocumentAnalysis();
  if (analysisTimer) clearInterval(analysisTimer);
  analysisTimer = setInterval(() => refreshDocumentAnalysis().catch(fail), 2500);
});
$("#analysis-copy").onclick = guard(async () => { if (analysisResultText) await copyText(analysisResultText); });

$("#dbopenoriginal").onclick = () => { if (dbDocId) window.open(`/api/docs/${dbDocId}/open`, "_blank", "noopener"); };
$("#dbrename").onclick = guard(async () => {
  if (!dbDocId) return;
  const name = prompt("Новое название документа:", dbDetail.name);
  if (name && name.trim()) { await api(`docs/${dbDocId}`, "PATCH", { name: name.trim() }); await loadDocs(); await selectDbDoc(dbDocId); }
});
$("#dbdelete").onclick = guard(async () => {
  if (!dbDocId || !confirm(`Удалить «${dbDetail.name}» из базы? Действие необратимо.`)) return;
  const id = dbDocId;
  await api(`docs/${id}`, "DELETE");
  sel.delete(id); clearDbDetail(); await loadDocs();
});
$("#dbaddfiles").onclick = () => { $("#file").dataset.a = ""; $("#file").click(); };
$("#dbaddfolder").onclick = () => $("#dir").click();
$("#dbaddnote").onclick = () => noteDlg("", "");
$("#dbrechunk").onclick = guard(async () => {
  const s = await api("status"), c = s.chunking;
  if (!c || !c.stale) return toast("Все документы уже используют текущий размер фрагментов.");
  if (!confirm(`Переразбить ${c.stale} документов по текущему размеру фрагментов? Повторное извлечение текста и OCR не выполняются.`)) return;
  const r = await api("rechunk", "POST", {});
  toast(r.queued ? `В очереди на переразбиение: ${r.queued}. Поиск продолжает работать на прежних фрагментах до замены.` : "Переразбиение не требуется.");
  await status(); await loadDocs();
});
$("#dbreindex").onclick = guard(async () => {
  if (!confirm("Полностью повторно обработать документы всех проектов? Будут повторены извлечение текста/OCR и создание индекса. Пока идёт обработка, документы не участвуют в поиске.")) return;
  const r = await api("reindex", "POST", {}); toast("В очереди документов: " + r.queued); await loadDocs();
});

/* ───────────── справочник обозначений ───────────── */
async function loadGlossary() {
  glossaryRows = await api("glossary");
  renderGlossary();
}
function renderGlossary() {
  const filter = ($("#glossfilter").value || "").trim().toLocaleLowerCase();
  const rows = glossaryRows.filter(x => (x.term + " " + x.expansion + " " + (x.notes || "")).toLocaleLowerCase().includes(filter));
  $("#glossarylist").innerHTML = rows.length ? rows.map(x => `<article class="gloss-entry"><div><b>${esc(x.term)}</b><p>${esc(x.expansion)}</p>${x.notes ? `<small class="dim">${esc(x.notes)}</small>` : ""}</div><div class="btnrow"><button type="button" data-gloss-edit="${x.id}">Изменить</button><button type="button" class="danger" data-gloss-delete="${x.id}">Удалить</button></div></article>`).join("")
    : `<p class="dim">${glossaryRows.length ? "Нет совпадений." : "Справочник пуст. Добавьте первое обозначение или сокращение."}</p>`;
}
function resetGlossaryForm() {
  $("#glossaryid").value = ""; $("#glossterm").value = ""; $("#glossexpansion").value = ""; $("#glossnotes").value = "";
  $("#glosssave").textContent = "Добавить запись";
}
$("#dbglossary").onclick = guard(async () => {
  if (!$("#glossarydlg").open) $("#glossarydlg").showModal();
  resetGlossaryForm(); await loadGlossary();
});
$("#glossfilter").oninput = renderGlossary;
$("#glossreset").onclick = resetGlossaryForm;
$("#glossarylist").onclick = guard(async e => {
  const edit = e.target.closest("[data-gloss-edit]"), del = e.target.closest("[data-gloss-delete]");
  if (edit) {
    const item = glossaryRows.find(x => x.id === +edit.dataset.glossEdit); if (!item) return;
    $("#glossaryid").value = item.id; $("#glossterm").value = item.term; $("#glossexpansion").value = item.expansion; $("#glossnotes").value = item.notes || "";
    $("#glosssave").textContent = "Сохранить изменения";
    $("#glossterm").focus();
  } else if (del) {
    const item = glossaryRows.find(x => x.id === +del.dataset.glossDelete); if (!item || !confirm(`Удалить обозначение «${item.term}»?`)) return;
    await api(`glossary/${item.id}`, "DELETE"); await loadGlossary();
    if (+$("#glossaryid").value === item.id) resetGlossaryForm();
  }
});
$("#glosssave").onclick = guard(async () => {
  const id = $("#glossaryid").value;
  const payload = { term: $("#glossterm").value.trim(), expansion: $("#glossexpansion").value.trim(), notes: $("#glossnotes").value.trim() };
  if (!payload.term || !payload.expansion) return toast("Укажите обозначение и его расшифровку/значение.", "err");
  await api(id ? `glossary/${id}` : "glossary", id ? "PATCH" : "POST", payload);
  resetGlossaryForm(); await loadGlossary(); toast(id ? "Запись справочника обновлена" : "Запись добавлена в справочник");
});

async function loadManualKnowledge() {
  manualRows = await api("manual-knowledge"); renderManualKnowledge();
}
function renderManualKnowledge() {
  const f = (($('#manualfilter').value || '').toLowerCase());
  const rows = manualRows.filter(x => (x.title + " " + x.text).toLowerCase().includes(f));
  $('#manuallist').innerHTML = rows.length ? rows.map(x => `<article class="gloss-entry"><div><b>${esc(x.title)}</b><p>${esc(x.text.slice(0,700))}${x.text.length>700?'…':''}</p><small class="dim">${x.source_doc_id ? `Источник: документ #${x.source_doc_id}${x.source_page ? `, стр. ${x.source_page}` : ''}` : 'Добавлено вручную'}</small></div><div class="btnrow"><button type="button" data-manual-edit="${x.id}">Изменить</button><button type="button" class="danger" data-manual-delete="${x.id}">Удалить</button></div></article>`).join('') : '<p class="dim">Нет ручных знаний, соответствующих фильтру.</p>';
}
function resetManualForm() { $('#manualid').value=''; $('#manualtitle').value=''; $('#manualtext').value=''; $('#manualsave').textContent='Добавить ручное знание'; }
$('#dbmanual').onclick = guard(async () => { $('#manualdlg').showModal(); resetManualForm(); await loadManualKnowledge(); });
$('#manualfilter').oninput = renderManualKnowledge;
$('#manualreset').onclick = resetManualForm;
$('#manualsave').onclick = guard(async () => {
  const id=$('#manualid').value, payload={title:$('#manualtitle').value.trim(),text:$('#manualtext').value.trim()};
  if (!payload.text) return toast('Введите текст знания.','err');
  await api(id ? `manual-knowledge/${id}` : 'manual-knowledge', id ? 'PATCH' : 'POST', payload);
  resetManualForm(); await loadManualKnowledge(); toast(id ? 'Ручное знание обновлено' : 'Ручное знание добавлено');
});
$('#manuallist').onclick = guard(async e => {
  const edit=e.target.closest('[data-manual-edit]'), del=e.target.closest('[data-manual-delete]');
  if (edit) { const x=manualRows.find(v=>v.id===+edit.dataset.manualEdit); if(!x)return; $('#manualid').value=x.id; $('#manualtitle').value=x.title; $('#manualtext').value=x.text; $('#manualsave').textContent='Сохранить изменения'; }
  if (del) { const x=manualRows.find(v=>v.id===+del.dataset.manualDelete); if(!x || !confirm(`Удалить ручное знание «${x.title}»?`))return; await api(`manual-knowledge/${x.id}`,'DELETE'); await loadManualKnowledge(); if(+$('#manualid').value===x.id)resetManualForm(); }
});

/* загрузка файлов: XHR ради индикатора выполнения */
const OK = /\.(pdf|doc|docx|xlsx|xlsm|txt|md|png|jpe?g|tiff?|bmp)$/i;
function xhrUpload(url, file, onprog) {
  return new Promise((res, rej) => {
    const x = new XMLHttpRequest();
    x.open("POST", url);
    x.upload.onprogress = e => { if (e.lengthComputable && onprog) onprog(e.loaded / e.total); };
    x.onload = () => { let j = null; try { j = JSON.parse(x.responseText); } catch (_) { /* не JSON */ } res({ ok: x.status >= 200 && x.status < 300, status: x.status, json: j }); };
    x.onerror = () => rej(new Error("сетевая ошибка"));
    x.send(file);
  });
}
async function up(files, attach) {
  const chatId = attach ? cur : null;            // чат фиксируется один раз: переключение чата во время загрузки не сбивает привязку
  const fl = files.filter(f => OK.test(f.name)), sk = files.length - fl.length, er = [];
  let n = 0, rp = 0, du = 0;
  for (const f of fl) {
    n++;
    const label = `Загрузка ${n}/${fl.length}: ${f.name}`; $("#upl").textContent = label; $("#dbstatus").textContent = label;
    if (f.size > LIM * 1024 * 1024) { er.push(f.name + ` (больше ${LIM} МБ)`); continue; }
    try {
      const url = "/api/upload?name=" + enc(f.name) + "&path=" + enc(f.webkitRelativePath || f._p || f.name) + (chatId ? "&chat=" + chatId : "");
      const r = await xhrUpload(url, f, p => { const progress = label + " · " + Math.round(p * 100) + "%"; $("#upl").textContent = progress; $("#dbstatus").textContent = progress; });
      if (!r.ok) er.push(f.name + (r.json && r.json.error ? " (" + r.json.error + ")" : ""));
      else { if (r.json.replaced) rp++; if (r.json.dup) du++; }
    } catch (e) { er.push(f.name + " (" + e.message + ")"); }
    if (n % 5 == 0) loadDocs();
  }
  $("#upl").textContent = `Добавлено: ${fl.length - er.length - du}` + (du ? `, дубликатов пропущено: ${du}` : "") + (rp ? ` (обновлено версий: ${rp})` : "") +
    (sk ? `, пропущено неподдерживаемых: ${sk}` : "") + (er.length ? `, ошибок: ${er.length} — ${er[0]}` : "") + ". Обработка идёт в фоне.";
  $("#dbstatus").textContent = $("#upl").textContent;
  if (chatId && chatId === cur) { try { sel = new Set((await api("chats/" + chatId)).docs); } catch (_) { /* не критично */ } }
  await loadDocs();
}
$("#att").onclick = () => { $("#file").dataset.a = 1; $("#file").click(); };
$("#addb").onclick = () => { $("#file").dataset.a = ""; $("#file").click(); };
$("#file").onchange = guard(async e => { const fs = [...e.target.files], a = !!e.target.dataset.a; e.target.value = ""; await up(fs, a); });
$("#addd").onclick = () => $("#dir").click();
$("#dir").onchange = guard(async e => { const fs = [...e.target.files]; e.target.value = ""; await up(fs, false); });
addEventListener("dragover", e => e.preventDefault());
async function walk(en) {
  if (en.isFile) { const f = await new Promise(r => en.file(r)); f._p = en.fullPath.slice(1); return [f]; }
  const rd = en.createReader(), o = [];
  for (;;) {
    const b = await new Promise(r => rd.readEntries(r)); if (!b.length) break;
    for (const x of b) o.push(...await walk(x));
  }
  return o;
}
addEventListener("drop", guard(async e => {
  e.preventDefault(); if (!cur) return;
  const en = [...e.dataTransfer.items].map(i => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean), fs = [...e.dataTransfer.files];
  await up(en.length ? (await Promise.all(en.map(walk))).flat() : fs, true);
}));

/* ───────────── записи в базу знаний ───────────── */
function noteDlg(t, x) { $("#ntitle").value = t || ""; $("#ntext").value = x || ""; $("#ndlg").showModal(); }
$("#newnote").onclick = () => noteDlg("", "");
$("#ntitle").onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); $("#ntext").focus(); } };
document.querySelectorAll("[data-close]").forEach(b => { b.onclick = () => b.closest("dialog").close(); });
$("#nsave").onclick = guard(async () => {
  const text = $("#ntext").value.trim(); if (!text) return toast("Введите текст записи.", "err");
  const r = await api("notes", "POST", { title: $("#ntitle").value.trim(), text });
  $("#ndlg").close(); $("#upl").textContent = r.dup ? "Такая ручная запись уже есть в базе." : "Ручное знание сохранено с приоритетом над документами.";
});
$("#reidx").onclick = guard(async () => {
  if (!confirm("Переиндексировать все документы всех проектов текущей embedding-моделью? Пока идёт обработка, документы не участвуют в поиске.")) return;
  const r = await api("reindex", "POST", {}); toast("В очереди документов: " + r.queued); await loadDocs();
});

/* ───────────── действия в сообщениях ───────────── */
$("#msgs").onclick = guard(async e => {
  const cp = e.target.closest("[data-copy]");
  if (cp) {
    await copyText(cp.closest(".code").querySelector("pre").textContent);
    cp.textContent = "Скопировано"; setTimeout(() => { cp.textContent = "Копировать"; }, 1500); return;
  }
  const op = e.target.closest("[data-open]");
  if (op) { e.preventDefault(); const [oid, pg] = op.dataset.open.split(":"); window.open("/api/docs/" + oid + "/open" + (pg ? "#page=" + pg : ""), "_blank"); return; }
  const rt = e.target.closest("[data-rate]");
  if (rt) {
    const [v, rid] = rt.dataset.rate.split(":"), mm = MS[rid]; if (!mm) return;
    const nv = mm.rating == +v ? 0 : +v;
    await api("messages/" + rid, "PATCH", { rating: nv }); mm.rating = nv || null; paint(mm._el, mm); return;
  }
  const cm = e.target.closest("[data-copymsg]");
  if (cm && MS[cm.dataset.copymsg]) { await copyText(splitThink(MS[cm.dataset.copymsg])[1]); toast("Ответ скопирован"); return; }
  const sv = e.target.closest("[data-save]");
  if (sv && MS[sv.dataset.save]) {
    const c = splitThink(MS[sv.dataset.save])[1];
    noteDlg(c.split("\n")[0].replace(/[#*`]/g, "").trim().slice(0, 80), c);
  }
});

/* ───────────── отправка ───────────── */
async function send() {
  if (busy) { ab && ab.abort(); return; }
  const targetChat = cur, t = $("#inp").value.trim();
  if (!t || !targetChat) return;
  $("#inp").value = ""; fit(); setBusy(true);
  const uEl = bubble({ role: "user", content: t });
  const m = { role: "assistant", content: "", thinking: "", sources: [], live: true, warns: [], errors: [] }, el = bubble(m);
  ab = new AbortController();
  let aborted = false, rejected = false;
  try {
    const r = await fetch(`/api/chats/${targetChat}/send`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ content: t }), signal: ab.signal });
    if (!r.ok) {
      let msg = "Ошибка сервера (HTTP " + r.status + ")";
      try { msg = (await r.json()).error || msg; } catch (_) { /* не JSON */ }
      // сообщение не принято сервером: убираем пузыри и возвращаем текст в поле ввода
      uEl.remove(); el.remove(); rejected = true;
      if (!$("#inp").value) { $("#inp").value = t; fit(); }
      toast(msg, "err");
    } else {
      nmsgs += 2;
      const rd = r.body.getReader(), dc = new TextDecoder(); let buf = "";
      for (;;) {
        const { done, value } = await rd.read(); if (done) break;
        buf += dc.decode(value, { stream: true });
        const ls = buf.split("\n"); buf = ls.pop();
        for (const l of ls) {
          if (!l) continue;
          let o; try { o = JSON.parse(l); } catch (_) { continue; }
          if (o.t == "tok") m.content += o.x;
          else if (o.t == "think") m.thinking += o.x;
          else if (o.t == "src") m.sources = o.x;
          else if (o.t == "err") m.errors.push(o.x);
          else if (o.t == "warn") m.warns.push(o.x);
          else if (o.t == "done") { m.stats = o.stats; m.id = o.id; }
          schedulePaint(el, m);
        }
      }
    }
  } catch (e) {
    if (e.name == "AbortError") aborted = true; else m.errors.push(e.message || String(e));
  }
  setBusy(false); ab = null;
  if (rejected) return;
  m.live = false; flushPaint(el, m);
  if (m.stats && m.stats.verifying) watchVerify(m);
  loadChats().catch(() => {});
  if (aborted) syncAfterStop(targetChat, nmsgs);
}
/* После «Стоп» сервер сохраняет уже полученную часть ответа — подтягиваем её id (кнопки оценки/копирования). */
async function syncAfterStop(id, expected) {
  for (let i = 0; i < 6; i++) {
    await new Promise(r => setTimeout(r, 700));
    if (cur !== id || busy) return;
    try {
      const j = await api("chats/" + id);
      if (j.msgs.length >= expected) { await open_(id); return; }
    } catch (_) { return; }
  }
}
$("#send").onclick = send;
$("#inp").onkeydown = e => { if (e.key == "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } };
$("#inp").oninput = fit;

/* ───────────── статус и настройки ───────────── */
/* Фактическое размещение моделей в Ollama (/api/ps) и видеопамять (nvidia-smi): видно, не ушла ли модель частично в CPU. */
let GPU = null;
function runtimeHtml(s, S, dot) {
  GPU = s.gpu || null;
  let h = "";
  if (s.gpu) h += `<div class="dim">GPU: ${esc(s.gpu.name)} — занято ${(s.gpu.used_mb / 1024).toFixed(1)} из ${(s.gpu.total_mb / 1024).toFixed(1)} ГБ</div>`;
  const L = s.loaded;
  if (L && !L.length) h += '<div class="dim">В памяти Ollama моделей нет — загрузятся при запросе</div>';
  let spill = false;
  for (const m of L || []) {
    const full = m.gpu_pct == null || m.gpu_pct >= 100;
    if (!full) spill = true;
    h += dot(full, `${esc(m.name)} в памяти: ${m.gpu_pct == null ? "?" : m.gpu_pct + "% GPU"}${m.ctx ? ", контекст " + m.ctx : ""}`, true);
  }
  if (spill) h += '<div class="dim">Часть модели в оперативной памяти — генерация заметно медленнее. Уменьшите num_ctx, переведите reranker на cpu или включите KV-кэш q8_0 (05_APPLY_OLLAMA_TUNING.bat).</div>';
  else if (L && L.length && s.gpu && S.num_ctx < 16384 && s.gpu.total_mb - s.gpu.used_mb >= 1536)
    h += `<div class="dim">Свободно ${((s.gpu.total_mb - s.gpu.used_mb) / 1024).toFixed(1)} ГБ видеопамяти: num_ctx можно увеличить (Настройки) и убедиться, что модели остаются на 100% GPU.</div>`;
  return h;
}

/* Нарезка на фрагменты: документы, проиндексированные с другим размером, переразбиваются из сохранённого текста (без OCR). */
function chunkingHtml(c, dot) {
  if (!c || !c.total) return "";
  if (c.running) return dot(false, `Переразбиение на фрагменты: осталось документов — ${c.running}`, true);
  if (!c.stale) return "";
  return dot(false, `Фрагменты: ${c.stale} из ${c.total} документов нарезаны не так, как в настройках (${c.size}/${c.overlap} симв.)`, true) +
    '<div><button type="button" class="sv" data-rechunk>Переразбить без OCR</button></div>';
}
async function rechunk(b) {
  if (b) { b.disabled = true; b.textContent = "Запуск…"; }
  try {
    const r = await api("rechunk", "POST", {});
    toast(r.queued ? `Переразбиение: документов в очереди — ${r.queued}. До замены поиск работает на прежних фрагментах.` : "Все документы уже нарезаны по текущим настройкам.");
    await loadDocs();
  } finally { status().catch(() => {}); }
}
$("#st").addEventListener("click", guard(async e => {
  const b = e.target.closest("[data-rechunk]");
  if (b && !b.disabled) await rechunk(b);
}));

/* Индикатор BGE reranker: показывает не только наличие файлов, но и фактическую работу (последний вызов, устройство, ошибки). */
function rerankerHtml(r, dot) {
  if (!r) return "";
  if (r.health == "disabled") return '<div class="dim">Reranker BGE выключен в настройках</div>';
  const dev = r.device && r.device != "auto" ? ` (${esc(r.device)}${r.dtype ? " " + esc(r.dtype) : ""}${r.vram_mb != null ? ", " + r.vram_mb + " МБ VRAM" : ""})` : "";
  const ago = r.last_ago_s == null ? "" : r.last_ago_s < 90 ? r.last_ago_s + " с назад" : Math.round(r.last_ago_s / 60) + " мин назад";
  const last = r.last_ms != null ? ` · последний вызов: ${r.last_pairs} фрагм. за ${Math.round(r.last_ms)} мс, ${ago}` : "";
  const test = r.selftest ? ` · проверка: ${r.selftest.ok ? "пройдена" : "НЕ пройдена"}` : "";
  const fails = r.failures ? ` · ошибок: ${r.failures}` : "";
  const line = {
    ok: dot(true, `Reranker BGE работает${dev}${last}${test}${fails}`),
    idle: dot(true, `Reranker BGE загружен${dev}, вызовов ещё не было${test}`),
    loading: dot(false, "Reranker BGE: загрузка модели…", true),
    ready: dot(false, "Reranker BGE: " + esc(r.message), true),
    degraded: dot(false, "Reranker BGE: " + esc(r.degraded_reason || "работает с ограничениями") + last, true),
    unavailable: dot(false, "Reranker BGE: " + esc(r.message))
  }[r.health] || "";
  return line + '<div><button type="button" class="sv" data-rrtest>Проверить reranker</button></div>';
}
$("#st").addEventListener("click", guard(async e => {
  const b = e.target.closest("[data-rrtest]");
  if (!b || b.disabled) return;
  b.disabled = true; b.textContent = "Проверка…";
  try {
    const r = await api("reranker/test", "POST", {});
    if (r.ok) toast(`Reranker исправен: релевантный ${r.good} > нерелевантного ${r.bad} · ${r.device || "?"} ${r.dtype || ""} · ${Math.round(r.ms)} мс`);
    else toast("Reranker не прошёл проверку: " + (r.error || "неизвестная ошибка"), "err");
  } finally { status().catch(() => {}); }
}));

async function status() {
  const [s, st] = await Promise.all([api("status"), api("settings")]), S = st.s, has = n => s.models.some(m => m == n || m == n + ":latest");
  LIM = S.max_upload_mb || 200;
  const dot = (ok, t, soft) => `<div class="${ok ? "ok" : soft ? "wn" : "no"}">● ${t}</div>`;
  $("#st").innerHTML = dot(s.ollama, "Ollama" + (s.busy ? " (занята)" : "")) + dot(has(S.chat_model), esc(S.chat_model)) + dot(has(S.embed_model), esc(S.embed_model) + " (эмбеддинги)") + runtimeHtml(s, S, dot) +
    dot(s.tess, "Tesseract" + (s.tess ? " (" + s.langs.filter(l => S.ocr_lang.split("+").includes(l)).join("+") + ")" : ""), s.ocr_engine == "abbyy") +
    dot(s.abbyy, "ABBYY FineReader" + (s.abbyy ? "" : " — FineCmd.exe не найден"), s.ocr_engine != "abbyy") + `<div class="dim">Движок OCR: <b>${s.ocr_engine == "abbyy" ? "ABBYY" : "Tesseract"}</b></div>` +
    dot(s.pdf, "PyMuPDF (PDF)") + rerankerHtml(s.reranker, dot) + chunkingHtml(s.chunking, dot) +
    dot(s.numpy, "numpy (быстрый поиск)" + (s.numpy ? "" : " — pip install numpy"), true) + dot(s.pil, "Pillow (предобработка OCR)" + (s.pil ? "" : " — pip install Pillow"), true) +
    `<div class="dim">Очередь документов: ${s.queue || 0} · ${esc(s.version || "")}</div>`;
}
const F = [["Подключение"], ["ollama_url", "Адрес Ollama (локальный)", "text"], ["chat_model", "Модель чата", "model"], ["embed_model", "Модель эмбеддингов (BGE-M3)", "text"], ["keep_alive", "Держать модель в памяти", "text"],
  ["Генерация"], ["think", "Режим размышления Qwen3 (think)", "bool"], ["temperature", "Temperature", "num"], ["top_p", "Top P", "num"], ["top_k", "Top K", "num"], ["min_p", "Min P", "num"], ["repeat_penalty", "Repeat penalty", "num"],
  ["num_ctx", "Контекст, токенов (num_ctx). Главный предел числа источников в ответе. Чем больше, тем больше видеопамяти под KV-кэш: для Qwen3-8B (Q4) на 8 ГБ ориентир 16384 при KV-кэше q8_0 (05_APPLY_OLLAMA_TUNING.bat), 32768 вероятно не поместится (оценка). Проверяйте по панели статуса: модели должны оставаться на 100% GPU", "num"], ["num_predict", "Макс. токенов ответа (-1 — без лимита)", "num"], ["seed", "Seed (-1 — случайный)", "num"], ["system_prompt", "Системный промпт", "area"],
  ["Проверка ответа"], ["verify_answers", "Проверять ответы по первоисточникам (в фоне, после ответа)", "bool"], ["verify_model", "Модель проверки (пусто — модель чата)", "model"],
  ["Документы и поиск"], ["auto_rename", "Переименовывать новые документы по содержимому (моделью чата)", "bool"], ["replace_versions", "Повторная загрузка файла с тем же именем заменяет прежнюю версию", "bool"],
  ["rag_neighbors", "Соседних фрагментов вокруг найденного (0–3, на остаток контекста)", "num"], ["rag_spread", "Добавлять фрагменты из начала и конца найденных документов", "bool"], ["rewrite_followups", "Переформулировать уточняющие вопросы моделью перед поиском", "bool"],
  ["rag_fill", "Заполнять контекст найденными фрагментами до предела (полнее, но ответ начинается позже)", "bool"], ["rag_top_k", "Сколько фрагментов искать (до 100; сколько войдёт в запрос, зависит от num_ctx)", "num"], ["rag_min_score", "Мин. релевантность (0–1)", "num"],
  ["full_doc", "Режим «только отмеченные»: подавать документ целиком, если помещается", "bool"], ["history_msgs", "Сообщений истории в контексте", "num"],
  ["chunk_size", "Размер фрагмента, симв. (200–4000). Новое значение по умолчанию — 2400 символов (ориентировочно 600–900 токенов с учётом структуры текста). Для уже загруженных документов примените «Переразбить без OCR»", "num"],
  ["chunk_overlap", "Перекрытие между фрагментами, симв. (по умолчанию 400; не больше половины размера чанка)", "num"],
  ["Reranker (BGE cross-encoder)"], ["reranker_enabled", "Переупорядочивать найденные фрагменты cross-encoder'ом", "bool"],
  ["reranker_model", "Модель или путь к папке (напр. models\\bge-reranker-v2-m3; относительный путь — от папки программы)", "text"],
  ["reranker_device", "Устройство: auto — CUDA, если доступна; cpu — не занимать видеопамять (на 8 ГБ VRAM это освобождает ≈1,1 ГБ для Ollama)", "sel", ["auto", "cuda", "cpu"]],
  ["OCR — выбор движка"], ["ocr_engine", "Движок OCR", "sel", ["tesseract", "abbyy"]],
  ["ABBYY FineReader (работает при движке «abbyy»)"], ["abbyy_cmd", "Путь к FineCmd.exe (пусто — автопоиск)", "text"], ["abbyy_lang", "Языки ABBYY (через пробел, напр.: Russian English)", "text"],
  ["abbyy_pdf_scope", "PDF → ABBYY: scans — только сканы и страницы без нормального слоя; mixed — ещё и страницы с растровыми вставками (штампы, таблицы-картинки); all — все страницы", "sel", ["scans", "mixed", "all"]],
  ["abbyy_timeout", "Таймаут одного запуска ABBYY (пакет до 50 страниц), сек", "num"], ["abbyy_fallback", "При сбое ABBYY распознавать Tesseract", "bool"],
  ["abbyy_embedded_images", "Изображения внутри DOCX/XLSX тоже через ABBYY (медленно: запуск на каждую картинку)", "bool"],
  ["OCR Tesseract (запасной движок и изображения в Office-файлах; распознавание всех страниц)"], ["ocr_lang", "Языки", "text"], ["tesseract_cmd", "Путь к tesseract", "text"], ["tessdata_dir", "Папка tessdata (необязательно)", "text"],
  ["ocr_dpi", "DPI при распознавании PDF", "num"], ["ocr_workers", "Параллельных потоков OCR", "num"], ["ocr_preprocess", "Предобработка сканов (серый, контраст, выравнивание наклона; нужен Pillow)", "bool"],
  ["pdf_tables", "Разбор таблиц в PDF (строки через « | »)", "bool"], ["max_upload_mb", "Макс. размер файла, МБ", "num"], ["max_pdf_pages", "Макс. страниц в PDF (0 — без ограничений)", "num"]];
const ctl = (f, v, ms) => {
  const [k, , t, o] = f;
  return t == "bool" ? `<input type="checkbox" name="${k}" ${v ? "checked" : ""}>`
    : t == "area" ? `<textarea name="${k}" rows="5">${esc(v)}</textarea>`
    : t == "sel" ? `<select name="${k}">${o.map(x => `<option ${x == v ? "selected" : ""}>${x}</option>`).join("")}</select>`
    : t == "model" ? `<input name="${k}" list="ml" value="${esc(v)}"><datalist id="ml">${ms.map(m => `<option value="${esc(m)}">`).join("")}</datalist>`
    : `<input name="${k}" ${t == "num" ? 'type="number" step="any"' : ""} value="${esc(v)}">`;
};
const fld = k => $("#dlg [name=" + k + "]");
const setv = o => Object.entries(o).forEach(([k, v]) => { const e = fld(k); if (!e) return; e.type == "checkbox" ? e.checked = v : e.value = v; });
$("#bset").onclick = guard(async () => {
  if (!notBusy()) return;
  const j = await api("settings"); DEFS = j.def;
  let ms = []; try { ms = (await api("status")).models; } catch (_) { /* Ollama недоступна — подсказок моделей не будет */ }
  $("#fm").innerHTML = F.map(f => f.length == 1 ? `<h4>${f[0]}</h4>` : `<label><span>${f[1]}</span>${ctl(f, j.s[f[0]], ms)}</label>`).join("");
  $("#dlg").showModal();
});
$("#p1").onclick = () => setv({ think: true, temperature: .6, top_p: .95, top_k: 20, min_p: 0 });
$("#p2").onclick = () => setv({ think: false, temperature: .7, top_p: .8, top_k: 20, min_p: 0 });
$("#p3").onclick = () => setv(DEFS);
$("#ssave").onclick = guard(async () => {
  const o = {};
  for (const f of F) {
    if (f.length == 1) continue;
    const e = fld(f[0]);
    if (f[2] == "bool") o[f[0]] = e.checked;
    else if (f[2] == "num") {
      const v = parseFloat(e.value);
      if (!isFinite(v)) throw new Error(`Поле «${f[1]}»: введите число`);
      o[f[0]] = v;
    } else o[f[0]] = e.value;
  }
  if (o.num_ctx > 16384 && GPU && GPU.total_mb <= 12288 && !confirm(`num_ctx=${o.num_ctx} при ${(GPU.total_mb / 1024).toFixed(0)} ГБ видеопамяти, скорее всего, вытеснит часть модели в CPU, и генерация сильно замедлится.\n\nСохранить всё равно? После сохранения проверьте в панели статуса, что модели остаются на 100% GPU.`)) return;
  const before = (await api("settings")).s;
  try {
    await api("settings", "PUT", o); $("#dlg").close(); await status(); toast("Настройки сохранены");
    if (o.chunk_size != before.chunk_size || o.chunk_overlap != before.chunk_overlap) {   // размер нарезки изменён: предлагаем применить к загруженным документам
      const c = (await api("status")).chunking;
      if (c && c.stale && !c.running && confirm(`Размер фрагментов изменён. Документов, нарезанных по-другому: ${c.stale} из ${c.total}.\n\nПереразбить их сейчас? Повторный OCR не нужен; до замены поиск работает на прежних фрагментах.`)) await rechunk(null);
    }
  }
  catch (e) {
    if (String(e.message).includes("Смена embedding-модели") && confirm(e.message + "\n\nПереиндексировать все документы сейчас?")) {
      o.reindex = true; await api("settings", "PUT", o); $("#dlg").close(); loadDocs(); status(); toast("Переиндексация запущена.");
    } else throw e;
  }
});

/* ───────────── подробная диагностика ───────────── */
let diagnosticStatus = { enabled: false, session_id: null };
async function refreshDiagnostics() {
  const s = await api("diagnostics");
  diagnosticStatus = s;
  $("#diag-enabled").checked = !!s.enabled;
  $("#diag-export").disabled = !s.session_id;
  $("#diag-state").innerHTML = s.enabled
    ? '<span class="ok">● Сбор событий включён</span> — можно воспроизводить проблему.'
    : '<span class="dim">● Сбор событий выключен</span>';
  $("#diag-session").textContent = s.session_id
    ? "Идентификатор сессии: " + s.session_id
    : "Сессия диагностики не создана. Включите сбор перед проверкой.";
  return s;
}
$("#bdiag").onclick = guard(async () => {
  await refreshDiagnostics();
  $("#diagdlg").showModal();
});
$("#diag-enabled").onchange = guard(async () => {
  const enabled = $("#diag-enabled").checked;
  $("#diag-enabled").disabled = true;
  try {
    await api("diagnostics", "POST", { enabled });
    await refreshDiagnostics();
    toast(enabled ? "Подробная диагностика включена" : "Сбор диагностических событий остановлен");
  } catch (e) {
    $("#diag-enabled").checked = !enabled;
    throw e;
  } finally { $("#diag-enabled").disabled = false; }
});
$("#diag-export").onclick = guard(async () => {
  if (!diagnosticStatus.session_id) throw new Error("Нет сессии диагностики для экспорта");
  const b = $("#diag-export");
  b.disabled = true; b.textContent = "Формирование архива…";
  try {
    const response = await fetch("/api/diagnostics/export", { cache: "no-store" });
    if (!response.ok) {
      let detail = {};
      try { detail = await response.json(); } catch (_) {}
      throw new Error(detail.error || "Не удалось скачать архив (HTTP " + response.status + ")");
    }
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url; link.download = "ollama-gui-diagnostics.zip";
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    toast("Диагностический архив подготовлен");
  } finally {
    b.textContent = "Скачать диагностический архив ZIP";
    b.disabled = !diagnosticStatus.session_id;
  }
});

/* ───────────── запуск ───────────── */
(async () => {
  try {
    await loadProjects(); await loadChats();
    chats.length ? await open_(chats[0].id) : await newChat();
    loadDocs().catch(fail); status().catch(() => {}); refreshDiagnostics().catch(() => {});
  } catch (e) { fail(e); }
  setInterval(() => { if (!document.hidden) status().catch(() => {}); }, 15000);
})();
