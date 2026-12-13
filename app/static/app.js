"use strict";
/* Interface publique. Tout texte issu du CV ou de l'offre est inséré avec textContent (jamais innerHTML). */

const $ = (id) => document.getElementById(id);
const STATUS = { acquise: "Acquise", a_valoriser: "À valoriser", proche: "Proche", manquante: "Manquante" };
const STATUS_HELP = {
  acquise: "Présente et visible sur votre CV",
  a_valoriser: "Présente dans votre CV mais peu visible",
  proche: "Une compétence voisine figure dans votre CV",
  manquante: "Absente de votre CV",
};
const DEFAULT_LIMITS = { min_cv_chars: 150, min_offer_chars: 120, max_text_chars: 60000, max_file_mb: 5 };
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const dateFmt = new Intl.DateTimeFormat("fr-FR", { dateStyle: "medium", timeStyle: "short" });
let limits = { ...DEFAULT_LIMITS };
let current = null;      // dernier rapport affiché (sert à l'export PDF et à l'avis)
let analysing = false;
let sectionSeq = 0;

function el(tag, props, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) n.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k != null && k !== false) n.append(k.nodeType ? k : document.createTextNode(k));
  return n;
}

/* Message d'état : kind = info | ok | warn | error ; texte vide = message masqué. */
function setMsg(node, kind, text, items = []) {
  node.replaceChildren();
  node.hidden = !text;
  if (!text) return;
  node.className = `msg ${kind}`;
  node.append(el("p", { text }));
  if (items.length) node.append(el("ul", {}, items.map((w) => el("li", { text: w }))));
}

async function api(path, opts) {
  let res;
  try {
    res = await fetch(path, opts);
  } catch (e) {
    throw new Error("Connexion impossible. Vérifiez votre réseau puis réessayez.");
  }
  if (!res.ok) {
    let msg = "Une erreur est survenue. Réessayez.";
    try { msg = (await res.json()).error.message || msg; } catch (e) { /* corps non JSON */ }
    throw new Error(msg);
  }
  return res;
}

const fmtDate = (iso) => {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "" : dateFmt.format(d);
};
const nb = (n) => n.toLocaleString("fr-FR");

/* ------------------------------------------------------------ saisie et contrôles */
function setFileHint(text) { $("cv-file-hint").textContent = text; }
const defaultFileHint = () => `PDF, DOCX ou texte · ${limits.max_file_mb} Mo max · ou glissez le fichier ici`;

async function loadLimits() {
  try {
    limits = { ...DEFAULT_LIMITS, ...(await (await api("/api/limits")).json()) };
  } catch (e) { /* valeurs par défaut */ }
  $("cv-min").textContent = `Minimum ${nb(limits.min_cv_chars)} caractères`;
  $("offer-min").textContent = `Minimum ${nb(limits.min_offer_chars)} caractères`;
  setFileHint(defaultFileHint());
  updateCounters();
}

function updateCounters() {
  for (const [id, min] of [["cv", limits.min_cv_chars], ["offer", limits.min_offer_chars]]) {
    const n = $(`${id}-text`).value.trim().length;   // même comptage que le serveur (espaces en début et fin ignorés)
    const count = $(`${id}-count`);
    count.textContent = `${nb(n)} caractère${n > 1 ? "s" : ""}`;
    count.classList.toggle("low", n > 0 && n < min);
    count.classList.toggle("high", n > limits.max_text_chars);
  }
  updateGo();
}

function missingItems() {
  const miss = [];
  if ($("cv-text").value.trim().length < limits.min_cv_chars) miss.push(`un CV d'au moins ${nb(limits.min_cv_chars)} caractères`);
  if ($("offer-text").value.trim().length < limits.min_offer_chars) miss.push(`une offre d'au moins ${nb(limits.min_offer_chars)} caractères`);
  if (!$("ack").checked) miss.push("votre accord sur le traitement de vos données");
  return miss;
}

function updateGo() {
  const miss = missingItems();
  $("go").disabled = analysing || miss.length > 0;
  $("go-hint").textContent = miss.length && !analysing ? `Pour lancer l'analyse : ${miss.join(", ")}.` : "";
}

/* Import du CV : bouton ou glisser-déposer. Le fichier n'est jamais conservé côté serveur. */
const dropzone = document.querySelector(".dropzone");
$("cv-file").addEventListener("change", (ev) => importCv(ev.target));
["dragenter", "dragover"].forEach((t) => dropzone.addEventListener(t, (ev) => { ev.preventDefault(); dropzone.classList.add("dragging"); }));
["dragleave", "drop"].forEach((t) => dropzone.addEventListener(t, () => dropzone.classList.remove("dragging")));
dropzone.addEventListener("drop", (ev) => {
  ev.preventDefault();
  const files = ev.dataTransfer && ev.dataTransfer.files;
  if (files && files.length) { $("cv-file").files = files; $("cv-file").dispatchEvent(new Event("change")); }
});

async function importCv(input) {
  const f = input.files[0];
  if (!f) return;
  setFileHint(f.name);
  setMsg($("cv-msg"), "info", "Lecture du fichier…");
  const fd = new FormData();
  fd.append("cv_file", f);
  try {
    const data = await (await api("/api/parse-cv", { method: "POST", body: fd })).json();
    $("cv-text").value = data.text;
    updateCounters();
    if (data.warnings.length) setMsg($("cv-msg"), "warn", "CV importé, avec des points à vérifier :", data.warnings);
    else setMsg($("cv-msg"), "ok", `CV importé (${nb(data.chars)} caractères). Vérifiez le texte ci-dessous avant d'analyser.`);
  } catch (e) {
    input.value = "";
    setFileHint(defaultFileHint());
    setMsg($("cv-msg"), "error", `${e.message} Vous pouvez réessayer ou coller le texte de votre CV ci-dessous.`);
  }
}

$("ack").addEventListener("change", updateGo);
$("cv-text").addEventListener("input", updateCounters);
$("offer-text").addEventListener("input", updateCounters);

/* ------------------------------------------------------------------- analyse */
$("go").addEventListener("click", analyse);

async function analyse() {
  setMsg($("err"), "", "");
  const fd = new FormData();
  fd.append("cv_text", $("cv-text").value);
  fd.append("offer_text", $("offer-text").value);
  fd.append("save_history", $("save").checked ? "true" : "false");
  analysing = true;
  updateGo();
  $("busy").hidden = false;
  const slow = setTimeout(() => { $("busy-text").textContent = "Encore quelques secondes…"; }, 8000);
  try {
    const report = await (await api("/api/analyze", { method: "POST", body: fd })).json();
    render(report);
    if (report.saved) loadHistory();
    focusResults();
  } catch (e) {
    setMsg($("err"), "error", e.message);
  } finally {
    clearTimeout(slow);
    $("busy-text").textContent = "Analyse en cours…";
    $("busy").hidden = true;
    analysing = false;
    updateGo();
  }
}

function focusResults() {
  const title = $("res-title");
  if (!title) return;
  title.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
  title.focus({ preventScroll: true });
}

/* ------------------------------------------------------------------- rapport */
function section(title, ...kids) {
  const id = `sec-${++sectionSeq}`;
  return el("section", { class: "card", "aria-labelledby": id }, el("h2", { id, text: title }), ...kids);
}

function render(r) {
  current = r;
  const root = $("results");
  root.replaceChildren();
  root.hidden = false;

  const total = Math.round(r.score.total);
  const counts = { acquise: 0, a_valoriser: 0, proche: 0, manquante: 0 };
  r.matches.forEach((m) => { counts[m.status] = (counts[m.status] || 0) + 1; });
  const statusOf = new Map(r.matches.map((m) => [`${m.requirement}|${m.skill}`, m.status]));

  // en-tête : score, répartition, actions
  const exportMsg = el("div", { class: "msg error", role: "alert" });
  exportMsg.hidden = true;
  root.append(el("section", { class: "card hero", "aria-labelledby": "res-title" },
    el("div", { class: "hero-top" },
      el("div", { class: "gauge", style: `--p:${Math.max(0, Math.min(100, total))}`, role: "img", "aria-label": `Score indicatif : ${total} sur 100` },
        el("span", { "aria-hidden": "true" }, String(total), el("small", { text: "sur 100" }))),
      el("div", { class: "hero-text" },
        el("p", { class: "eyebrow", text: "Résultat de l'analyse" }),
        el("h2", { id: "res-title", tabindex: "-1", text: r.offer.title || "Votre compatibilité avec l'offre" }),
        el("p", { class: "estimation", text: "Score indicatif : une estimation, pas une décision de recrutement." }))),
    el("ul", { class: "kpis", "aria-label": "Répartition des compétences" },
      Object.keys(STATUS).map((st) => el("li", { class: `kpi s-${st}` }, el("b", { text: String(counts[st]) }), STATUS[st]))),
    r.saved ? el("p", { class: "saved-note", text: "✓ Analyse enregistrée dans votre historique." }) : null,
    el("div", { class: "actions no-print" },
      el("button", { class: "primary", type: "button", text: "Exporter en PDF", onclick: (ev) => exportPdf(ev.currentTarget, exportMsg) }),
      el("button", { type: "button", text: "Nouvelle analyse", onclick: newAnalysis })),
    exportMsg));

  if (r.warnings.length) root.append(el("div", { class: "msg warn" }, el("p", { text: "À savoir" }), el("ul", {}, r.warnings.map((x) => el("li", { text: x })))));

  // score et décomposition (B2, B5, BNF9)
  root.append(section("Comment ce score est calculé",
    el("p", { class: "estimation", text: r.score.disclaimer }),
    el("div", { class: "table-wrap" },
      el("table", { class: "stack" },
        el("thead", {}, el("tr", {}, ["Facteur", "Poids", "Points", "Détail"].map((h) => el("th", { scope: "col", text: h })))),
        el("tbody", {}, r.score.factors.map((f) => el("tr", {},
          el("td", { "data-label": "Facteur", text: f.label }),
          el("td", { "data-label": "Poids", text: `${Math.round(f.weight * 100)} %` }),
          el("td", { "data-label": "Points", text: String(f.points) }),
          el("td", { "data-label": "Détail", text: f.explanation }))))))));

  // offre comprise (B1) ; la couleur de chaque compétence reprend son statut dans le CV
  const o = r.offer;
  const facts = [];
  if (o.min_years) facts.push(`Expérience demandée : ${o.min_years} an(s)`);
  o.qualifications.forEach((q) => facts.push(`Qualification : ${q}`));
  const chips = (list, req) => el("ul", { class: "chips", "aria-label": req === "required" ? "Compétences requises" : "Compétences souhaitées" },
    list.length ? list.map((s) => {
      const st = statusOf.get(`${req}|${s.name}`);
      return el("li", { class: st ? `chip s-${st}` : "chip", text: s.name });
    }) : el("li", { class: "hint", text: "—" }));
  root.append(section(`Ce que l'offre demande${o.title ? " — " + o.title : ""}`,
    el("h3", { text: "Compétences requises" }), chips(o.required, "required"),
    el("h3", { text: "Compétences souhaitées" }), chips(o.preferred, "preferred"),
    el("p", { class: "hint", text: "Les couleurs indiquent le statut de chaque compétence dans votre CV." }),
    facts.length ? el("ul", { class: "recs" }, facts.map((f) => el("li", { text: f }))) : null,
    o.missions.length ? el("details", { class: "missions" }, el("summary", { text: "Missions détectées" }), el("ul", { class: "recs" }, o.missions.map((m) => el("li", { text: m })))) : null));

  // écarts (B3)
  const cols = Object.keys(STATUS).map((st) => {
    const ms = r.matches.filter((m) => m.status === st);
    return el("div", { class: `col c-${st}` },
      el("h3", {}, el("span", { class: `pill s-${st}`, text: STATUS[st] }), el("span", { text: String(ms.length) })),
      el("p", { class: "hint", text: STATUS_HELP[st] }),
      ms.length ? el("ul", {}, ms.map((m) => el("li", {},
        m.skill, " ", el("span", { class: "hint", text: m.requirement === "required" ? "(requise)" : "(souhaitée)" }),
        m.status === "proche" && m.matched_with ? el("span", { class: "ev", text: `Votre CV mentionne : ${m.matched_with}` }) : null,
        m.status === "a_valoriser" && m.evidence ? el("span", { class: "ev", text: `Dans votre CV : « ${m.evidence} »` }) : null))) : el("p", { class: "hint", text: "Aucune" }));
  });
  root.append(section("Analyse des écarts", el("div", { class: "cols" }, cols)));

  // points forts et recommandations (B4) : statuts séparés
  if (r.strengths.length) root.append(section("Vos points forts", el("ul", { class: "recs" }, r.strengths.map((s) => el("li", { text: s })))));
  const rs = r.recommendations;
  const own = rs.recommendations.filter((x) => x.basis === "cv");
  const grow = rs.recommendations.filter((x) => x.basis === "suggestion");
  const body = [el("p", { text: rs.summary })];
  if (own.length) body.push(el("h3", { text: "À mettre en avant (fondé sur votre CV)" }), el("ul", { class: "recs" }, own.map((x) => el("li", { text: x.text }))));
  if (grow.length) body.push(el("div", { class: "suggest" },
    el("p", { class: "tag", text: "Suggestions — compétences non acquises" }),
    el("p", { class: "hint", text: "Ces points sont à acquérir : ils ne sont pas présentés comme acquis." }),
    el("ul", { class: "recs" }, grow.map((x) => el("li", { text: x.text })))));
  const v = r.verification;
  body.push(el("p", { class: "estimation", text:
    `Vérification de fidélité : chaque recommandation a été comparée au contenu de votre CV et de l'offre. ` +
    `Générateur : ${v.generator}${v.fallback_used ? " (repli)" : ""} · tentatives : ${v.attempts}` +
    (v.rejected.length ? ` · ${v.rejected.length} élément(s) rejeté(s) automatiquement.` : ".") }));
  root.append(section("Recommandations personnalisées", ...body));

  // avis d'utilité (BNF8), en bas du rapport
  const rateMsg = el("p", { class: "hint", role: "status" });
  const stars = el("div", { class: "stars", role: "group", "aria-label": "Note d'utilité" },
    [1, 2, 3, 4, 5].map((n) => el("button", { type: "button", "aria-label": `Donner ${n} sur 5`, "aria-pressed": "false", text: "★", onclick: () => rate(n, stars, rateMsg) })));
  root.append(section("Ce rapport vous a-t-il été utile ?", stars, rateMsg));
}

async function exportPdf(btn, msgNode) {
  if (!current) return;
  const body = { ...current };
  delete body.saved;
  const label = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Préparation…";
  setMsg(msgNode, "error", "");
  try {
    const blob = await (await api("/api/export-pdf", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) })).blob();
    const url = URL.createObjectURL(blob);
    const a = el("a", { href: url, download: `rapport-${current.id}.pdf` });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  } catch (e) {
    setMsg(msgNode, "error", e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = label;
  }
}

function newAnalysis() {
  const s1 = $("s1");
  s1.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
  $("cv-text").focus({ preventScroll: true });
}

async function rate(n, box, msgNode) {
  try {
    await api("/api/feedback", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ report_id: current.id, rating: n }) });
    box.querySelectorAll("button").forEach((b, i) => {
      b.textContent = i < n ? "★" : "☆";
      b.setAttribute("aria-pressed", String(i === n - 1));
      b.disabled = true;
    });
    msgNode.className = "hint";
    msgNode.textContent = `Merci ! Votre note : ${n} sur 5.`;
  } catch (e) {
    msgNode.className = "hint error-text";
    msgNode.textContent = e.message;
  }
}

/* ---------------------------------------------------------------- historique */
function historyItem(it) {
  const title = it.title || "Offre sans intitulé";
  return el("li", { class: "hist-item" },
    el("div", { class: "hist-main" },
      el("strong", { text: title }),
      el("span", { class: "hint", text: fmtDate(it.created_at) })),
    el("span", { class: "score-pill", text: `${Math.round(it.score)} / 100` }),
    el("div", { class: "hist-actions" },
      el("button", { type: "button", text: "Ouvrir", onclick: () => openHistory(it.id) }),
      el("button", { type: "button", class: "link danger", text: "Supprimer", onclick: () => removeHistory(it) })));
}

async function loadHistory() {
  try {
    const items = await (await api("/api/history")).json();
    $("hist").replaceChildren(...items.map(historyItem));
    $("hist-empty").hidden = items.length > 0;
    $("hist-clear").hidden = items.length === 0;
    setMsg($("hist-msg"), "error", "");
  } catch (e) {
    setMsg($("hist-msg"), "error", `Impossible de charger votre historique. ${e.message}`);
  }
}

async function openHistory(id) {
  try {
    render(await (await api(`/api/history/${id}`)).json());
    focusResults();
  } catch (e) {
    setMsg($("hist-msg"), "error", e.message);
  }
}

async function removeHistory(it) {
  if (!confirm(`Supprimer l'analyse « ${it.title || "Offre sans intitulé"} » de votre historique ?`)) return;
  try {
    await api(`/api/history/${it.id}`, { method: "DELETE" });
    await loadHistory();
  } catch (e) {
    setMsg($("hist-msg"), "error", e.message);
  }
}

$("hist-clear").addEventListener("click", async () => {
  if (!confirm("Supprimer toutes vos analyses conservées ?")) return;
  try {
    await api("/api/history", { method: "DELETE" });
    await loadHistory();
  } catch (e) {
    setMsg($("hist-msg"), "error", e.message);
  }
});

/* ------------------------------------------------------------------ démarrage */
updateCounters();
loadLimits();
loadHistory();
