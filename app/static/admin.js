"use strict";
/* Administration. Le jeton reste en mémoire (jamais dans le stockage du navigateur).
   Seules les valeurs modifiées sont envoyées ; une valeur hors liste est conservée, jamais remplacée en silence. */

const $ = (id) => document.getElementById(id);
const dateFmt = new Intl.DateTimeFormat("fr-FR", { dateStyle: "short", timeStyle: "medium" });
const LEVEL = { ERROR: "Erreur", WARNING: "Avertissement", INFO: "Info" };
const FIELDS = [
  { id: "emb-backend", path: ["embeddings", "backend"], kind: "select", label: "Backend d'embeddings" },
  { id: "emb-model", path: ["embeddings", "model"], kind: "text", label: "Modèle d'embeddings" },
  { id: "llm-backend", path: ["llm", "backend"], kind: "select", label: "Backend du modèle de langage" },
  { id: "llm-model", path: ["llm", "model"], kind: "text", label: "Modèle de langage" },
  { id: "llm-url", path: ["llm", "base_url"], kind: "text", label: "URL de base" },
  { id: "llm-keyenv", path: ["llm", "api_key_env"], kind: "text", label: "Variable de clé d'API" },
  { id: "llm-temp", path: ["llm", "temperature"], kind: "number", label: "Température" },
  { id: "tau-h", path: ["thresholds", "tau_h"], kind: "number", label: "Seuil τ_h" },
  { id: "tau-b", path: ["thresholds", "tau_b"], kind: "number", label: "Seuil τ_b" },
  { id: "w-required", path: ["weights", "required"], kind: "number", label: "Poids des compétences requises" },
  { id: "w-preferred", path: ["weights", "preferred"], kind: "number", label: "Poids des compétences souhaitées" },
  { id: "w-experience", path: ["weights", "experience"], kind: "number", label: "Poids de l'expérience" },
  { id: "w-education", path: ["weights", "education"], kind: "number", label: "Poids de la formation" },
  { id: "w-semantic", path: ["weights", "semantic"], kind: "number", label: "Poids de la proximité sémantique" },
];
const WEIGHTS = FIELDS.filter((f) => f.path[0] === "weights");
const field = (id) => FIELDS.find((f) => f.id === id);

let token = "";
let baseline = {};      // valeurs lues à l'affichage : référence pour repérer les modifications
let lastConfig = null;  // configuration effective renvoyée par le serveur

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

async function api(path, opts = {}) {
  const headers = { "X-Admin-Token": token, ...(opts.headers || {}) };
  if (opts.body) headers["content-type"] = "application/json";
  let res;
  try {
    res = await fetch(path, { ...opts, headers });
  } catch (e) {
    throw new Error("Connexion impossible au serveur.");
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error((body.error && body.error.message) || "Erreur inattendue.");
    err.status = res.status;
    throw err;
  }
  return body;
}

const getPath = (obj, path) => path.reduce((o, k) => (o == null ? undefined : o[k]), obj);
function setPath(obj, path, value) {
  let o = obj;
  for (const k of path.slice(0, -1)) { o[k] = o[k] || {}; o = o[k]; }
  o[path[path.length - 1]] = value;
  return obj;
}
const same = (a, b) => a === b || (Number.isNaN(a) && Number.isNaN(b));
const fmtTs = (iso) => {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : dateFmt.format(d);
};

/* ------------------------------------------------------------- formulaire */
function readField(f) {
  const raw = $(f.id).value;
  if (f.kind === "number") return raw.trim() === "" ? NaN : Number(raw);
  return raw.trim();
}

function ensureOption(select, value) {
  if (value && ![...select.options].some((o) => o.value === value)) select.append(new Option(value, value));
}

function writeField(f, value) {
  const node = $(f.id);
  if (f.kind === "select") ensureOption(node, value);
  node.value = value == null ? "" : String(value);
}

const snapshot = () => Object.fromEntries(FIELDS.map((f) => [f.id, readField(f)]));
const changedFields = () => (Object.keys(baseline).length ? FIELDS.filter((f) => !same(readField(f), baseline[f.id])) : []);

function fillForm(cfg) {
  lastConfig = cfg;
  for (const f of FIELDS) writeField(f, getPath(cfg, f.path));
  baseline = snapshot();
  clearErrors();
  updateDirty();
}

function updateDirty() {
  const n = changedFields().length;
  $("dirty").textContent = n ? `${n} modification${n > 1 ? "s" : ""} non enregistrée${n > 1 ? "s" : ""}` : "Aucune modification";
  $("save").disabled = n === 0;
  $("reset").disabled = n === 0;
  const sum = WEIGHTS.reduce((s, f) => s + (Number.isFinite(readField(f)) ? readField(f) : 0), 0);
  $("w-sum").textContent = `Somme des poids : ${sum.toLocaleString("fr-FR", { maximumFractionDigits: 2 })}. ` +
    "Le score renormalise les poids : leur somme n'a pas besoin d'être égale à 1.";
}

/* Validation côté navigateur (le serveur revalide de toute façon). */
function validate() {
  const errors = [];
  const bad = (id, msg) => errors.push({ id, msg });
  const th = readField(field("tau-h"));
  const tb = readField(field("tau-b"));
  const temp = readField(field("llm-temp"));
  if (!(th > 0 && th <= 1)) bad("tau-h", "Entrez un nombre supérieur à 0 et inférieur ou égal à 1.");
  if (!(tb > 0 && tb <= 1)) bad("tau-b", "Entrez un nombre supérieur à 0 et inférieur ou égal à 1.");
  else if (tb >= th) bad("tau-b", "τ_b doit être strictement inférieur à τ_h.");
  if (!(temp >= 0 && temp <= 1.5)) bad("llm-temp", "La température doit être comprise entre 0 et 1,5.");
  WEIGHTS.forEach((f) => { if (!(readField(f) >= 0)) bad(f.id, "Entrez un poids positif ou nul."); });
  const sum = WEIGHTS.reduce((s, f) => s + (readField(f) > 0 ? readField(f) : 0), 0);
  if (!errors.length && !(sum > 0)) bad("w-required", "Au moins un poids doit être positif.");
  return errors;
}

function clearErrors() {
  document.querySelectorAll("#config-form .field-error").forEach((p) => { p.hidden = true; p.textContent = ""; });
  document.querySelectorAll("#config-form [aria-invalid]").forEach((n) => n.removeAttribute("aria-invalid"));
}

function showErrors(errors) {
  clearErrors();
  for (const { id, msg } of errors) {
    const p = $(`e-${id}`);
    if (p) { p.textContent = msg; p.hidden = false; }
    $(id).setAttribute("aria-invalid", "true");
  }
}

/* ------------------------------------------------------------ état et journaux */
function renderStatus(s) {
  const st = s.stats;
  const tiles = [
    [st.analyses_ok, "Analyses réussies", "journaux des 90 derniers jours"],
    [st.errors, "Erreurs", "dans les journaux conservés"],
    [st.history_rows, "Historiques conservés", "analyses sauvegardées avec accord"],
    [st.feedback_avg == null ? "—" : `${st.feedback_avg} / 5`, "Note moyenne", `${st.feedback_count} avis`],
  ];
  $("stats").replaceChildren(...tiles.map(([value, label, hint]) => el("div", { class: "stat" },
    el("b", { text: String(value) }), el("span", { text: label }), el("span", { class: "hint", text: hint }))));

  const { embeddings: emb, llm } = s;
  const keyText = llm.backend === "template" ? "Non requise (mode hors ligne)"
    : llm.cle_api_presente ? "Détectée sur le serveur" : "Non détectée : vérifiez la variable d'environnement";
  $("facts").replaceChildren(
    el("dt", { text: "Embeddings actifs" }),
    el("dd", {}, emb.actif, emb.repli_pourquoi ? el("small", { text: `Repli : ${emb.repli_pourquoi}` }) : null),
    el("dt", { text: "Modèle de langage" }),
    el("dd", { text: llm.backend + (llm.model ? ` · ${llm.model}` : "") }),
    el("dt", { text: "Clé d'API" }),
    el("dd", { text: keyText }));
}

function logRow(r) {
  return el("tr", {},
    el("td", { "data-label": "Date", text: fmtTs(r.ts) }),
    el("td", { "data-label": "Niveau" }, el("span", { class: `lvl lvl-${r.level}`, text: LEVEL[r.level] || r.level })),
    el("td", { "data-label": "Événement", text: r.event }),
    el("td", { "data-label": "Détail", class: "detail", text: r.detail || "—" }));
}

async function loadLogs() {
  try {
    const lvl = $("lvl").value;
    const rows = await api(`/api/admin/logs?limit=100${lvl ? `&level=${lvl}` : ""}`);
    $("logs").replaceChildren(...(rows.length ? rows.map(logRow)
      : [el("tr", {}, el("td", { colspan: "4", class: "empty", text: "Aucun événement pour ce filtre." }))]));
    setMsg($("logs-msg"), "error", "");
  } catch (e) {
    handleError(e, $("logs-msg"));
  }
}

async function refreshStatus() {
  renderStatus(await api("/api/admin/status"));
}

/* ------------------------------------------------------------- session */
function showPanel(on) {
  $("login").hidden = on;
  $("panel").hidden = !on;
  $("logout").hidden = !on;
  if (!on) {
    $("token").value = "";
    $("token").focus();
  }
}

function lock(message) {
  token = "";
  baseline = {};
  showPanel(false);
  setMsg($("err"), message ? "error" : "", message);
}

function handleError(e, node) {
  if (e.status === 401 || e.status === 403) lock("Session expirée ou jeton modifié. Reconnectez-vous.");
  else setMsg(node, "error", e.message);
}

async function loadAll() {
  const [status, cfg] = await Promise.all([api("/api/admin/status"), api("/api/admin/config")]);
  renderStatus(status);
  fillForm(cfg);
  await loadLogs();
}

$("login-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  token = $("token").value.trim();
  setMsg($("err"), "", "");
  if (!token) {
    setMsg($("err"), "error", "Saisissez le jeton d'administration.");
    return;
  }
  $("connect").disabled = true;
  try {
    await loadAll();
    showPanel(true);
  } catch (e) {
    token = "";
    setMsg($("err"), "error", e.message);
  } finally {
    $("connect").disabled = false;
  }
});

$("logout").addEventListener("click", () => {
  if (changedFields().length && !confirm("Des modifications ne sont pas enregistrées. Se déconnecter quand même ?")) return;
  lock("");
});

$("refresh").addEventListener("click", async () => {
  setMsg($("state-msg"), "", "");
  try {
    await refreshStatus();
    await loadLogs();
  } catch (e) {
    handleError(e, $("state-msg"));
  }
});

$("reload").addEventListener("click", loadLogs);
$("lvl").addEventListener("change", loadLogs);

/* ------------------------------------------------------------- enregistrement */
$("config-form").addEventListener("input", () => {
  setMsg($("save-msg"), "", "");
  if (document.querySelector("#config-form [aria-invalid]")) showErrors(validate());
  updateDirty();
});

$("config-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const errors = validate();
  showErrors(errors);
  if (errors.length) {
    setMsg($("save-msg"), "error", "Corrigez les champs signalés avant d'enregistrer.");
    $(errors[0].id).focus();
    return;
  }
  const changed = changedFields();
  if (!changed.length) {
    setMsg($("save-msg"), "info", "Aucune modification à enregistrer.");
    return;
  }
  const requested = Object.fromEntries(changed.map((f) => [f.id, readField(f)]));
  const patch = {};
  changed.forEach((f) => setPath(patch, f.path, requested[f.id]));
  $("save").disabled = true;
  try {
    const saved = await api("/api/admin/config", { method: "PUT", body: JSON.stringify(patch) });
    fillForm(saved);
    const overridden = changed.filter((f) => !same(getPath(saved, f.path), requested[f.id]));
    if (overridden.length) {
      setMsg($("save-msg"), "warn",
        "Enregistré, mais certaines valeurs restent inchangées : une variable d'environnement du serveur les remplace.",
        overridden.map((f) => `${f.label} : valeur active « ${getPath(saved, f.path)} »`));
    } else {
      setMsg($("save-msg"), "ok", "Configuration enregistrée.");
    }
    refreshStatus().catch(() => {});
  } catch (e) {
    handleError(e, $("save-msg"));
  } finally {
    updateDirty();
  }
});

$("reset").addEventListener("click", () => {
  fillForm(lastConfig);
  setMsg($("save-msg"), "", "");
});

window.addEventListener("beforeunload", (ev) => {
  if (!$("panel").hidden && changedFields().length) {
    ev.preventDefault();
    ev.returnValue = "";
  }
});

/* ------------------------------------------------------------- maintenance */
$("test").addEventListener("click", async (ev) => {
  const btn = ev.currentTarget;
  const label = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Test en cours…";
  setMsg($("maint-msg"), "", "");
  try {
    const r = await api("/api/admin/test-llm", { method: "POST" });
    setMsg($("maint-msg"), r.ok ? "ok" : "error", r.detail);
    await loadLogs();
  } catch (e) {
    handleError(e, $("maint-msg"));
  } finally {
    btn.disabled = false;
    btn.textContent = label;
  }
});

$("purge").addEventListener("click", async () => {
  if (!confirm("Lancer la purge maintenant ? Les fichiers temporaires et les analyses arrivées à échéance seront supprimés.")) return;
  setMsg($("maint-msg"), "", "");
  try {
    const r = await api("/api/admin/purge", { method: "POST" });
    setMsg($("maint-msg"), "ok", `Purge terminée : ${r.files} fichier(s) temporaire(s) et ${r.history_rows} analyse(s) supprimée(s).`);
    await refreshStatus();
  } catch (e) {
    handleError(e, $("maint-msg"));
  }
});

$("token").focus();
