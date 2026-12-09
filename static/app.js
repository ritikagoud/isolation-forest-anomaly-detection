"use strict";

const $ = (id) => document.getElementById(id);
const ROW_INDEX = "__row__", SCORE = "__score__";
const LABEL_HINT = /label|outlier|anomal|fraud|defect/i;
const DEBOUNCE_MS = 250;
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const state = { dataset: null, source: null, result: null, requestId: 0, timer: null };

// ---------- API helpers ----------
async function api(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw Object.assign(new Error(body.error || `Request failed (${response.status})`), { status: response.status });
  return body;
}

function showError(message) {
  $("error").hidden = !message;
  $("error").textContent = message || "";
}

function setBusy(busy) { document.body.classList.toggle("busy", busy); }

// ---------- Loading data ----------
async function loadDataset(source) {
  showError("");
  setBusy(true);
  $("status").textContent = "Loading data…";
  try {
    const form = new FormData();
    const request = source.file
      ? (form.append("file", source.file), api("/api/upload", { method: "POST", body: form }))
      : api(`/api/examples/${source.example}`, { method: "POST" });
    state.dataset = await request;
    state.source = source;
    initControls();
    await runDetection();
  } catch (err) {
    showError(err.message);
    $("status").textContent = "";
  } finally {
    setBusy(false);
  }
}

function initControls() {
  const { columns, ignored_columns: ignored } = state.dataset;
  const labelGuess = columns.find((c) => LABEL_HINT.test(c) && isBinary(state.dataset.data[c]));

  $("features").replaceChildren(...columns.map((col) => {
    const wrapper = document.createElement("label");
    wrapper.className = "check";
    const box = Object.assign(document.createElement("input"), { type: "checkbox", value: col, checked: col !== labelGuess });
    box.addEventListener("change", onFeaturesChanged);
    wrapper.append(box, col);
    return wrapper;
  }));

  const none = new Option("None", "");
  $("labelColumn").replaceChildren(none, ...columns.map((c) => new Option(c, c)));
  $("labelColumn").value = labelGuess || "";

  $("modelControls").hidden = false;
  $("featureControls").hidden = false;
  refreshAxisOptions();
  if (ignored.length) $("status").dataset.note = `Ignored non-numeric columns: ${ignored.join(", ")}.`;
  else delete $("status").dataset.note;
}

const isBinary = (values) => values.every((v) => v === null || v === 0 || v === 1);
const selectedFeatures = () => [...document.querySelectorAll("#features input:checked")].map((b) => b.value);

function refreshAxisOptions() {
  const features = selectedFeatures();
  const options = [...features.map((f) => [f, f]), [ROW_INDEX, "Row number"], [SCORE, "Anomaly score"]];
  for (const [id, fallbackIndex] of [["axisX", 0], ["axisY", 1]]) {
    const select = $(id), previous = select.value;
    select.replaceChildren(...options.map(([value, label]) => new Option(label, value)));
    const keep = options.some(([value]) => value === previous);
    select.value = keep ? previous : (features[fallbackIndex] ?? (id === "axisY" ? SCORE : ROW_INDEX));
  }
}

// ---------- Detection ----------
function currentParams() {
  return {
    dataset_id: state.dataset.dataset_id,
    features: selectedFeatures(),
    contamination: $("autoContamination").checked ? "auto" : Number($("contamination").value),
    n_estimators: Number($("estimators").value),
    label_column: $("labelColumn").value || null,
  };
}

async function runDetection(retried = false) {
  const params = currentParams();
  if (!params.features.length) { showError("Select at least one feature column."); return; }
  const id = ++state.requestId;                        // ignore stale responses from earlier slider positions
  showError("");
  setBusy(true);
  try {
    const result = await api("/api/detect", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(params),
    });
    if (id !== state.requestId) return;
    state.result = result;
    render();
  } catch (err) {
    if (id !== state.requestId) return;
    if (err.status === 404 && !retried) {                // server cache expired: re-upload transparently
      state.dataset = await api(...reuploadArgs());
      return runDetection(true);
    }
    showError(err.message);
  } finally {
    if (id === state.requestId) setBusy(false);
  }
}

function reuploadArgs() {
  const { source } = state;
  if (source.file) { const form = new FormData(); form.append("file", source.file); return ["/api/upload", { method: "POST", body: form }]; }
  return [`/api/examples/${source.example}`, { method: "POST" }];
}

function scheduleDetection() {
  clearTimeout(state.timer);
  state.timer = setTimeout(runDetection, DEBOUNCE_MS);
}

function onFeaturesChanged() { refreshAxisOptions(); scheduleDetection(); }

// ---------- Rendering ----------
function axisValues(axis) {
  if (axis === ROW_INDEX) return state.dataset.data[state.dataset.columns[0]].map((_, i) => i);
  if (axis === SCORE) return state.result.scores;
  return state.dataset.data[axis];
}
const axisLabel = (axis) => (axis === ROW_INDEX ? "Row number" : axis === SCORE ? "Anomaly score" : axis);

function render() {
  const { result, dataset } = state;
  const share = ((result.n_anomalies / result.n_scored) * 100).toFixed(1);
  $("status").textContent = `${dataset.name}: ${dataset.rows.toLocaleString()} rows. ${$("status").dataset.note || ""}`;
  $("results").hidden = false;
  renderSummary(share);
  renderScatter();
  renderHistogram();
  renderTable();
}

function stat(value, label, hot = false) {
  const el = document.createElement("div");
  el.className = "stat" + (hot ? " hot" : "");
  el.innerHTML = `<b></b><span></span>`;
  el.firstChild.textContent = value;
  el.lastChild.textContent = label;
  return el;
}

function renderSummary(share) {
  const { result } = state;
  const items = [
    stat(result.n_anomalies.toLocaleString(), `flagged (${share}% of rows)`, true),
    stat(result.threshold.toFixed(3), "score cut-off"),
    stat(result.n_scored.toLocaleString(), result.n_skipped ? `rows scored (${result.n_skipped} skipped, missing values)` : "rows scored"),
  ];
  if (result.metrics) {
    const m = result.metrics;
    items.push(stat(m.precision.toFixed(2), "precision vs known anomalies"),
               stat(m.recall.toFixed(2), `recall (${m.true_anomalies} known anomalies)`));
  }
  $("summary").replaceChildren(...items);
}

function plotLayout(extra = {}) {
  const ink = css("--ink"), grid = css("--rule");
  return {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "Schibsted Grotesk, system-ui, sans-serif", color: ink, size: 13 },
    margin: { l: 56, r: 16, t: 8, b: 48 }, hoverlabel: { font: { family: "Schibsted Grotesk" } },
    xaxis: { gridcolor: grid, zerolinecolor: grid }, yaxis: { gridcolor: grid, zerolinecolor: grid },
    legend: { orientation: "h", y: 1.08 }, ...extra,
  };
}

function renderScatter() {
  const { result } = state;
  const xs = axisValues($("axisX").value), ys = axisValues($("axisY").value);
  const scored = result.labels.map((l, i) => i).filter((i) => result.labels[i] !== null);
  const pick = (indices, values) => indices.map((i) => values[i]);
  const common = { mode: "markers", type: "scattergl", hovertemplate: "Row %{customdata[0]}<br>Score %{customdata[1]}<extra></extra>" };
  let traces;

  if ($("colorMode").value === "score") {
    traces = [{ ...common, x: pick(scored, xs), y: pick(scored, ys), customdata: scored.map((i) => [i, result.scores[i]]),
      marker: { size: 7, color: pick(scored, result.scores), colorscale: [[0, css("--normal")], [1, css("--anomaly")]],
        colorbar: { title: "Score", thickness: 12 } }, name: "Rows", showlegend: false }];
  } else {
    const normal = scored.filter((i) => result.labels[i] === 0), flagged = scored.filter((i) => result.labels[i] === 1);
    const trace = (indices, name, color, size, opacity) => ({ ...common, name, x: pick(indices, xs), y: pick(indices, ys),
      customdata: indices.map((i) => [i, result.scores[i]]), marker: { size, color, opacity, line: { width: 0 } } });
    traces = [trace(normal, `Normal (${normal.length})`, css("--normal"), 6, 0.55),
              trace(flagged, `Anomaly (${flagged.length})`, css("--anomaly"), 9, 0.95)];
  }
  const layout = plotLayout({ xaxis: { title: axisLabel($("axisX").value), gridcolor: css("--rule") },
                              yaxis: { title: axisLabel($("axisY").value), gridcolor: css("--rule") } });
  Plotly.react("scatter", traces, layout, { responsive: true, displaylogo: false });
}

function renderHistogram() {
  const { result } = state;
  const byClass = (flag) => result.scores.filter((s, i) => s !== null && result.labels[i] === flag);
  const bin = { start: 0, end: 1, size: 0.02 };
  const traces = [
    { type: "histogram", x: byClass(0), xbins: bin, name: "Normal", marker: { color: css("--normal") } },
    { type: "histogram", x: byClass(1), xbins: bin, name: "Anomaly", marker: { color: css("--anomaly") } },
  ];
  const layout = plotLayout({
    barmode: "stack", xaxis: { title: "Anomaly score (higher = easier to isolate)", range: [0.25, 1], gridcolor: css("--rule") },
    yaxis: { title: "Rows", gridcolor: css("--rule") }, margin: { l: 52, r: 12, t: 44, b: 48 }, legend: { orientation: "h", y: 1.22 },
    shapes: [{ type: "line", x0: result.threshold, x1: result.threshold, yref: "paper", y0: 0, y1: 1,
               line: { color: css("--ink"), width: 1.5, dash: "dot" } }],
    annotations: [{ x: result.threshold, y: 1, yref: "paper", text: "cut-off", showarrow: false, xanchor: "left", yanchor: "top" }],
  });
  Plotly.react("histogram", traces, layout, { responsive: true, displaylogo: false });
}

function renderTable() {
  const { result, dataset } = state;
  const features = selectedFeatures().slice(0, 4);
  const ranked = result.scores.map((s, i) => [i, s]).filter(([, s]) => s !== null).sort((a, b) => b[1] - a[1]).slice(0, 15);
  const cell = (tag, text, className) => Object.assign(document.createElement(tag), { textContent: text, className: className || "" });
  const head = document.createElement("tr");
  head.append(...["Row", "Score", ...features].map((h) => cell("th", h)));
  const rows = ranked.map(([i, score]) => {
    const tr = document.createElement("tr");
    tr.append(cell("td", i), cell("td", score.toFixed(3), "score"), ...features.map((f) => cell("td", dataset.data[f][i])));
    return tr;
  });
  $("topTable").replaceChildren(head, ...rows);
}

// ---------- Wiring ----------
async function init() {
  const examples = await api("/api/examples");
  $("examples").replaceChildren(...examples.map((ex) => {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-pressed", "false");
    button.innerHTML = "<b></b><span></span>";
    button.firstChild.textContent = ex.name;
    button.lastChild.textContent = ex.description;
    button.addEventListener("click", () => {
      document.querySelectorAll("#examples button").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
      loadDataset({ example: ex.id });
    });
    return button;
  }));
  $("examples").firstChild.click();
}

$("contamination").addEventListener("input", () => {
  $("contaminationOut").textContent = `${(Number($("contamination").value) * 100).toFixed(1)}%`;
  scheduleDetection();
});
$("autoContamination").addEventListener("change", () => {
  $("contamination").disabled = $("autoContamination").checked;
  $("contaminationOut").textContent = $("autoContamination").checked ? "auto" : `${(Number($("contamination").value) * 100).toFixed(1)}%`;
  scheduleDetection();
});
$("estimators").addEventListener("input", () => {
  $("estimatorsOut").textContent = $("estimators").value;
  scheduleDetection();
});
$("labelColumn").addEventListener("change", () => {
  document.querySelectorAll("#features input").forEach((b) => { if (b.value === $("labelColumn").value) b.checked = false; });
  onFeaturesChanged();
});
for (const id of ["axisX", "axisY", "colorMode"]) $(id).addEventListener("change", () => state.result && renderScatter());

$("file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (file) {
    document.querySelectorAll("#examples button").forEach((b) => b.setAttribute("aria-pressed", "false"));
    loadDataset({ file });
  }
});
const drop = $("drop");
for (const type of ["dragenter", "dragover"]) drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.add("over"); });
for (const type of ["dragleave", "drop"]) drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.remove("over"); });
drop.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) loadDataset({ file: e.dataTransfer.files[0] }); });

init().catch((err) => showError(err.message));
