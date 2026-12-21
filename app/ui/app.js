// MediTrust interface renderer (runs in the browser through Gradio's gr.HTML js_on_load).
// Gradio provides `element` (the component root) and `server` (the Python server functions of app/api.py).
// All interface state lives in this browser tab only; the server keeps nothing between calls. No number shown here is
// written in this file: every metric comes from the server, which reads results/ and the frozen register.

const root = element.querySelector('#mt');
const PAGE = root.dataset.page;
const MAX_BYTES = 10 * 1024 * 1024;
const $ = s => root.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const paths = {
  grid: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  scan: 'M8 3H4a1 1 0 0 0-1 1v4m13-5h4a1 1 0 0 1 1 1v4M3 16v4a1 1 0 0 0 1 1h4m13-5v4a1 1 0 0 1-1 1h-4M2 12h20M7 9q5-6 10 0M7 15q5 6 10 0',
  network: 'M9 2h6v5H9zM2 17h6v5H2zM16 17h6v5h-6zM12 7v5M5 17v-5h14v5',
  shield: 'M12 2l9 4v6q-1 7-9 10-8-3-9-10V6zM8 12l3 3 5-6',
  chip: 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  book: 'M12 6Q8 3 2 5v15q6-2 10 1 4-3 10-1V5q-6-2-10 1v15',
  arrow: 'M4 12h16m-6-6 6 6-6 6', next: 'M9 6l6 6-6 6', back: 'M15 6l-6 6 6 6', cross: 'M6 6l12 12M6 18L18 6', menu: 'M3 6h18M3 12h18M3 18h18',
  info: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v6m0-10v.4',
  target: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M18 12a6 6 0 1 1-12 0 6 6 0 1 1 12 0M13.3 12a1.3 1.3 0 1 1-2.6 0 1.3 1.3 0 1 1 2.6 0',
  graph: 'M2 13h5l3-9 4 16 3-10 2 3h3', layers: 'M2 8l10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5',
  clock: 'M21 13a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 13l4-4M9 1h6M12 1v3M19 6l2-2',
  check: 'M4 12l5 5L20 6', eye: 'M2 12q10-15 20 0-10 15-20 0M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  bars: 'M4 20v-6m5 6V8m6 12V4m5 16V10', flask: 'M8 3h8m-6 0v6L3 20q0 1 1 1h16q1 0 1-1L14 9V3M7 14h10',
  upload: 'M12 16V4m-5 5 5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3',
  alert: 'M12 3l10 18H2zM12 10v5m0 3v.4'
};
const icon = (k, n = 18) => '<svg aria-hidden="true" width="' + n + '" height="' + n + '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' + paths[k] + '"/></svg>';
const fmt = n => Number(n).toLocaleString('en-US');
const pct = (v, d = 2) => (v * 100).toFixed(d) + '%';
const clr = ['#7144c5', '#097e78', '#b84680', '#4567ac'];
const badge = (k, i = 0) => '<span class="ic" style="background:' + clr[i] + '13;color:' + clr[i] + '">' + icon(k, 20) + '</span>';
const logo = '<svg width="36" height="36" viewBox="-20 -20 40 40" aria-hidden="true">' + [0, 1, 2, 3].map(i => '<path transform="rotate(' + i * 90 + ')" fill="' + ['#e7c1ff', '#b393fa', '#9376f8', '#f4a9d3'][i] + '" d="M-6 -19H1Q6 -19 6 -14V-5L0 1-6-5Z"/>').join('') + '<circle r="4" fill="#241c39"/></svg>';
const ROUTES = [
  ['overview', '/', 'Overview', 'grid'], ['analysis', '/analysis', 'Image analysis', 'scan'],
  ['federated', '/federated', 'Federated learning', 'network'], ['trust', '/trust', 'Trust & robustness', 'shield'],
  ['edge', '/edge', 'Edge AI', 'chip']];
const PAGE_TITLE = (ROUTES.find(r => r[0] === PAGE) || ROUTES[0])[2];
const VKEY = ['int8', 'fp32'];
const VNAME = {int8: 'INT8 dynamic', fp32: 'FP32'};

const S = {ref: 0, idx: 0, mode: 0, overlay: false, all: false, opacity: 100, user: null, uploadError: null,
  cmp: {}, expl: {}, ov: null, ex: null, loadError: null, uid: 0, edge: null, edgeSession: null, edgeThreads: 't0', edgeAll: false};

async function call(name, ...args) {
  try {
    const r = await server[name](...args);
    return r == null ? {error: 'Empty answer from the local server.'} : r;
  } catch (e) {
    return {error: 'The local server did not answer. Check that the application is still running.'};
  }
}

// Decorative histology slide of the hero (same seeded drawing as the validated mock-up; no data).
function art() {
  let seed = 33, r = () => ((seed = seed * 16807 % 2147483647) / 2147483647), cells = '';
  for (let i = 0; i < 1350; i++) {
    let a = r() * 6.283, b = Math.sqrt(r()) * (1 + .09 * Math.sin(4 * a) + .12 * Math.cos(7 * a)), x = b * Math.cos(a) * 95, y = b * Math.sin(a) * 71;
    let w = Math.sqrt((x + 5) ** 2 + (y - 6) ** 2);
    if (w < 20 + 5 * Math.cos(4 * a) || Math.hypot(x - 52, y + 24) < 12) continue;
    cells += '<ellipse cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" rx="' + (.9 + r() * 2.8).toFixed(2) + '" ry="' + (.8 + r() * 2.0).toFixed(2) + '" fill="' + ['#9b469f', '#e774b5', '#6749b1', '#e397d0', '#cb58a7', '#643a9f'][i % 6] + '" opacity="' + (.4 + r() * .6).toFixed(1) + '"/>';
  }
  let slides = '';
  for (let j = 2; j >= 0; j--) {
    slides += '<g transform="translate(260 ' + (90 + j * 40) + ')"><path d="M-181 2v6Q-181 12-174 15L37 96Q45 99 53 95L177 11Q182 8 182 0L47 82Z" fill="url(#mt-side)" stroke="#9567d0" stroke-width=".7"/><path d="M-177 -4L-54 -86Q-48 -90-40 -87L177 -5Q187 -1 177 6L54 89Q47 93 38 90L-176 9Q-188 4-177 -4Z" fill="url(#mt-glass)" stroke="#fff" stroke-width="2"/><g transform="matrix(.87 .33 -.74 .5 -1 2)">' + (j == 0 ? '<path d="M-151 -81h54V84h-54z" fill="#fff" opacity=".84"/><path d="M-125 -49V48m-11-96v51" stroke="#b4a6e9" stroke-width="4"/><g transform="translate(24 0)">' + cells + '</g>' : '<path d="M-147 -67h290V68h-290z" stroke="#fff" fill="#8c70de" opacity=".24" stroke-width="2"/>') + '</g></g>';
  }
  return '<div class="art" aria-hidden="true"><svg viewBox="0 0 505 270"><defs><linearGradient id="mt-glass" x2="1" y2=".6"><stop stop-color="#fff" stop-opacity=".99"/><stop offset=".48" stop-color="#edeafe" stop-opacity=".89"/><stop offset="1" stop-color="#c8abf9" stop-opacity=".73"/></linearGradient><linearGradient id="mt-side"><stop stop-color="#b49ceb"/><stop offset=".6" stop-color="#9770dc"/><stop offset=".64" stop-color="#e7d5fa"/><stop offset="1" stop-color="#9670d7"/></linearGradient><filter id="mt-blur"><feGaussianBlur stdDeviation="13"/></filter></defs><ellipse cx="254" cy="210" rx="142" ry="30" fill="#7441ae" opacity=".23" filter="url(#mt-blur)"/><g fill="none" stroke="#a588d9" stroke-width="1.1"><ellipse cx="260" cy="135" rx="238" ry="98" transform="rotate(-15 260 135)" opacity=".65"/><path d="M50 95h22m-11-11v22M428 192h22m-11-11v22M387 30h14m-7-7v14"/></g><circle cx="50" cy="126" r="5" fill="#ad7bdd"/><circle cx="475" cy="132" r="6" fill="#dc78af"/>' + slides + '</svg></div>';
}

function segment(labels, sel, act, name) {
  return '<div class="seg row" role="group" aria-label="' + name + '">' + labels.map((l, i) => '<button type="button" aria-pressed="' + (sel == i) + '" class="' + (sel == i ? 'on' : '') + '" data-act="' + act + '" data-i="' + i + '">' + l + '</button>').join('') + '</div>';
}

function sourceText(v) {
  if (!v || !v.source) return '';
  const s = v.source;
  return 'Source: ' + s.file + ' · ' + s.field + [s.model, s.engine, s.split, s.platform, s.note, s.qr0_cell && 'QR0 cell ' + s.qr0_cell].filter(x => x && x !== '—').map(x => ' · ' + x).join('');
}

function shell() {
  const nav = ROUTES.map(([key, href, name, ic], i) => (i === 2 ? '<div class="cap">Research</div>' : '') +
    '<a class="btn' + (key === PAGE ? ' active' : '') + '" href="' + href + '"' + (key === PAGE ? ' aria-current="page"' : '') + '>' + icon(ic, 19) + name + '</a>').join('');
  root.innerHTML = '<div class="scrim" data-act="close-menu"></div>' +
    '<aside aria-label="Main navigation"><div class="brand">' + logo + 'MediTrust</div><nav><div class="cap">Workspace</div>' + nav + '</nav>' +
    '<div class="bottom"><button type="button" data-act="sources">' + icon('book') + 'Data sources</button><div class="caution"><b class="row">' + icon('flask', 16) + 'Research prototype</b>For research only.<br>Not for clinical use.</div></div></aside>' +
    '<div class="mt-main"><header class="mt-header"><div class="row"><button type="button" class="mobile" aria-label="Menu" data-act="open-menu">' + icon('menu') + '</button><span class="crumb row sub">' + (ROUTES.findIndex(r => r[0] === PAGE) >= 2 ? 'Research' : 'Workspace') + ' ' + icon('next', 14) + '</span><b>' + PAGE_TITLE + '</b></div>' +
    '<div class="row"><div class="tag" title="Runs on this computer only (127.0.0.1); nothing is sent to an external service"><i class="dot"></i><span>Local · Offline</span></div><span class="pill" style="background:#fff1e6;color:#9a4a12" title="Research prototype">Not for clinical use</span>' +
    '<button type="button" class="help" aria-label="About this prototype" data-act="about">' + icon('info') + '<span>About</span></button></div></header>' +
    '<article tabindex="-1"></article></div><dialog aria-labelledby="mt-dlg-title"></dialog>' +
    '<input type="file" id="mt-file" class="sr" tabindex="-1" aria-hidden="true" accept="image/png,image/jpeg,image/tiff,image/bmp,image/webp,.tif,.tiff">' +
    '<div class="sr" aria-live="polite" id="mt-live"></div>';
  document.title = 'MediTrust · ' + PAGE_TITLE;
}

function footer() {
  return '<footer class="line mt-footer"><span>PathMNIST · MedMNIST · CC BY 4.0</span><span>Research prototype · Not for clinical use</span></footer>';
}

function render() {
  const a = $('article');
  let body;
  if (PAGE === 'overview') body = overview();
  else if (PAGE === 'analysis') body = analysis();
  else if (PAGE === 'edge') body = edgeView();
  else body = placeholder();
  a.innerHTML = body + footer();
}

function loading(text) {
  return '<div class="card" style="margin-top:4px"><p>' + esc(text) + '</p></div>';
}

function errorCard(text) {
  return '<div class="note err row" style="margin-top:4px" role="alert">' + icon('alert', 19) + '<span>' + esc(text) + '</span></div>';
}

// ---------------------------------------------------------------- Overview
function overview() {
  const hero = '<section class="hero">' + art() + '<div class="cap row">' + icon('layers', 16) + ' Computational pathology</div><h1>Tissue classification</h1><p>Explore how a federated vision transformer classifies<br class="hiddenSmall"> nine tissue types in colorectal histology.</p><a class="btn primary" href="/analysis">Explore samples ' + icon('arrow', 17) + '</a></section>';
  if (S.loadError) return hero + '<div style="margin-top:20px">' + errorCard(S.loadError) + '</div>';
  if (!S.ov) return hero + '<div style="margin-top:20px">' + loading('Reading the archived results…') + '</div>';
  const o = S.ov, key = VKEY[S.ref], c = o.cards[key], sel = c;
  const mb = b => (b / 1e6).toFixed(2) + ' MB';
  const kpis = [
    ['target', 'Accuracy', pct(c.accuracy.value), fmt(o.n_test.value) + ' test images', c.accuracy],
    ['graph', 'Macro F1', pct(c.macro_f1.value), '9 classes · ' + fmt(o.n_test.value) + ' test images', c.macro_f1],
    ['layers', 'Model size', mb(c.size_bytes.value), 'ONNX file · ' + (S.ref ? 'FP32 reference' : (c.size_reduction.value * 100).toFixed(1) + '% smaller than FP32'), c.size_bytes],
    ['clock', 'Median latency', c.latency_p50_ms.value.toFixed(2) + ' ms', 'ONNX only · Batch 1 · ' + o.n_bench.value + ' validation images', c.latency_p50_ms]];
  const cov = sel.coverage.value;
  return hero +
    '<div class="line section"><div><h2>Model performance</h2><p style="font-size:13px">DeiT-Tiny · FedAvg · ONNX graph of M*</p></div>' + segment(['INT8 dynamic', 'FP32'], S.ref, 'ref', 'Model variant') + '</div>' +
    '<div class="grid kpis">' + kpis.map(([ic, title, v, note, src], i) => '<div class="card kpi" title="' + esc(sourceText(src)) + '"><div class="row">' + badge(ic, i) + title + '</div><div class="big">' + v.replace(/(%|MB|ms)/, '<em>$1</em>') + '</div><small>' + note + '</small></div>').join('') + '</div>' +
    '<div class="grid panels"><section class="card"><div class="panelhead line"><div><h2>Prediction coverage</h2><p>' + fmt(o.n_test.value) + ' test images at the ' + pct(o.tau.value) + ' confidence threshold</p></div><button type="button" aria-label="Coverage details" class="mut" data-act="coverage">' + icon('info') + '</button></div>' +
    '<div class="row coverage"><div class="donut" style="--cov:' + pct(cov) + '" title="' + esc(sourceText(sel.coverage)) + '"><div><b>' + pct(cov) + '</b><small>Accepted</small></div></div><div class="legend">' +
    [['Accepted', sel.n_accepted, '#7251cd'], ['Expert review', sel.n_flagged, '#f2afcc']].map(([n, v, k]) => '<div class="line" title="' + esc(sourceText(v)) + '"><div class="row"><i class="key" style="background:' + k + '"></i>' + n + '</div><b>' + fmt(v.value) + '</b></div>').join('') + '</div></div>' +
    '<div class="row note" title="' + esc(sourceText(sel.accuracy_accepted)) + '">' + icon('shield', 21) + '<span>Accuracy among accepted predictions was <b>' + pct(sel.accuracy_accepted.value) + '</b> with ' + fmt(sel.errors_accepted.value) + ' errors.</span></div></section>' +
    '<section class="card"><div class="panelhead line"><div><h2>Tissue atlas</h2><p>PathMNIST validation samples</p></div><a class="btn link" href="/analysis">View all ' + o.n_examples + ' ' + icon('arrow', 15) + '</a></div><div class="grid atlas">' +
    o.atlas.map(t => '<a class="btn tile" href="/analysis?sample=' + t.position + '" data-act="atlas" data-i="' + t.position + '" aria-label="Analyse a ' + esc(t.label_short) + ' sample with ' + VNAME[VKEY[S.ref]] + '"><img class="pic" alt="" src="' + t.src + '"><b>' + esc(t.label_short) + '</b></a>').join('') + '</div></section></div>' +
    '<small style="display:block;margin-top:15px">Latency: fixed reference, local session 2, automatic threads; median of ONNX inference only on ' + o.n_bench.value + ' validation images, not the latency of the application. Accuracy, F1 and coverage: E5 test evaluation, ONNX Runtime on Colab CPU. Every value is checked against the published QR0 table. <a class="link" style="display:inline-flex" href="/edge">Edge AI details ' + icon('next', 13) + '</a> <button type="button" class="link" style="display:inline-flex" data-act="sources">All sources ' + icon('next', 13) + '</button></small>';
}

// ---------------------------------------------------------------- Image analysis
// Display strings (confidence_display, probabilities_display, tau_display) are computed by the server
// (app/display.py) after the frozen decision; this file never rounds a probability itself.
function currentCmp() { return S.user ? S.user.compare : S.cmp[S.idx]; }
function currentExpl() { return S.user ? S.user.expl : S.expl[S.idx]; }
function ready(cmp) { return cmp && !cmp.error && !(S.user && S.user.pending); }
function statusPill(p, size) {
  const rule = 'Confidence bin ' + fmt(p.confidence_bin) + (p.accepted ? ' >= ' : ' < ') + fmt(p.threshold_bin) + ' (frozen rule)';
  return p.accepted ? '<span class="status" title="' + rule + '">' + icon('check', size || 15) + 'Accepted</span>'
    : '<span class="status review" title="' + rule + '">' + icon('eye', size || 15) + 'Expert review required</span>';
}
const STATUS_WORD = p => p.accepted ? 'accepted' : 'expert review required';
const CASE_PILL = {
  status_differs: ['Review status differs', 'The two variants predict the same class but take different review decisions.'],
  class_differs: ['Classes differ', 'The two variants predict different classes.'],
  class_and_status_differ: ['Classes and review status differ', 'The two variants predict different classes and take different review decisions.']};

function disagreementNote(cmp) {
  if (cmp.case === 'agree') return '';
  const short = S.ex.classes_short;
  const d = k => '<b>' + VNAME[k] + '</b>: ' + esc(short[cmp[k].class_index]) + ', ' + cmp[k].confidence_display + ', ' + STATUS_WORD(cmp[k]);
  const head = cmp.case === 'status_differs' ? 'Review status differs between INT8 and FP32.' :
    cmp.case === 'class_differs' ? 'INT8 and FP32 disagree on the class.' : 'INT8 and FP32 disagree on the class and on the review status.';
  return '<div class="note warn row" style="margin-top:14px;align-items:flex-start" role="status">' + icon('info', 19) + '<span><b>' + head + '</b> ' +
    d('int8') + '; ' + d('fp32') + '. Each decision uses the same frozen threshold; no combined decision is made.</span></div>';
}

function variantColumn(cmp, k) {
  const v = cmp[k];
  return '<div class="light"><small>ONNX ' + VNAME[k] + '</small><div class="vclass">' + esc(v.class_full) + '</div>' +
    '<div class="vbottom"><small>Calibrated confidence</small><b class="vconf">' + v.confidence_display + '</b>' +
    '<div class="bar" role="img" aria-label="' + VNAME[k] + ' calibrated confidence ' + v.confidence_display + '"><div class="fill" style="width:' + (v.confidence_units / 1000) + '%"></div></div>' +
    '<div style="margin-top:10px">' + statusPill(v, 14) + '</div></div></div>';
}

function predictionCard() {
  const cmp = currentCmp();
  if (S.user && S.user.pending || !cmp) return '<section class="card" aria-busy="true"><div class="line"><h2>Prediction</h2></div><p class="loading-line" style="margin-top:12px">' + icon('clock', 16) + 'Running ONNX inference on this computer…</p></section>';
  if (cmp.error) return '<section class="card"><div class="line"><h2>Prediction</h2></div><div style="margin-top:12px">' + errorCard(cmp.error) + '</div>' +
    (S.user ? '' : '<button type="button" class="outline" style="margin-top:12px" data-act="retry">Try again</button>') + '</section>';
  const names = S.ex.classes_full;
  let body;
  if (S.mode === 2) {
    // Compare: both individual results with the same weight; no combined confidence and no combined decision.
    const same = cmp.agree_class;
    const pill = cmp.case === 'agree' ? statusPill(cmp.int8) : '<span class="status neutral" title="' + CASE_PILL[cmp.case][1] + '">' + icon('info', 15) + CASE_PILL[cmp.case][0] + '</span>';
    body = '<div class="line"><h2>Prediction</h2>' + pill + '</div>' +
      '<div class="diag">' + (same ? esc(cmp.int8.class_full) : 'Model disagreement') + '</div>' +
      '<div class="line"><small>Review threshold, same for both variants</small><b style="font-size:12px">' + cmp.int8.tau_display + '</b></div>' +
      '<div class="compare grid">' + variantColumn(cmp, 'int8') + variantColumn(cmp, 'fp32') + '</div>' + disagreementNote(cmp);
  } else {
    const p = cmp[S.mode === 1 ? 'fp32' : 'int8'];
    const q = p.probabilities, ord = q.map((v, i) => i).sort((a, b) => q[b] - q[a] || a - b);
    body = '<div class="line"><h2>Prediction</h2>' + statusPill(p) + '</div><div class="diag">' + esc(p.class_full) + '</div>' +
      '<div class="line"><span class="sub">Calibrated confidence</span><b style="color:var(--purple);font-size:20px">' + p.confidence_display + '</b></div>' +
      '<div class="bar" role="img" aria-label="Calibrated confidence ' + p.confidence_display + '"><div class="fill" style="width:' + (p.confidence_units / 1000) + '%"></div></div>' +
      '<div class="line" style="margin-top:9px" title="Frozen rule: accepted if floor(confidence × ' + fmt(p.bins) + ') >= ' + fmt(p.threshold_bin) + '. This image: bin ' + fmt(p.confidence_bin) + '."><small>Review threshold</small><b style="font-size:12px">' + p.tau_display + '</b></div>' +
      '<div class="hr"></div><div class="line"><b>Class probabilities</b><button type="button" class="link" data-act="all">' + (S.all ? 'Top 3' : 'All 9 classes') + ' ' + icon('next', 14) + '</button></div>' +
      ord.slice(0, S.all ? 9 : 3).map((i, j) => '<div class="line rank"><div class="row"><small>0' + (j + 1) + '</small><span>' + esc(names[i]) + '</span></div><b>' + p.probabilities_display[i] + '</b></div>').join('') +
      disagreementNote(cmp);
  }
  const agreeTxt = {agree: 'FP32 and INT8 agree on class and status', status_differs: 'Same class, review status differs',
    class_differs: 'Classes differ', class_and_status_differ: 'Classes and status differ'}[cmp.case];
  body += '<div class="hr"></div><div class="line compact"><span class="row" style="color:' + (cmp.case === 'agree' ? 'var(--green)' : 'var(--amber)') + '">' + icon(cmp.case === 'agree' ? 'check' : 'info', 16) + agreeTxt + '</span><span class="mut">ONNX · M* · computed now</span></div>';
  return '<section class="card" id="mt-prediction">' + body + '</section>';
}

function attentionBlock(expl, cmp) {
  // Text under "Attention rollout · PyTorch FP32", plus the explicit class check against the ONNX prediction(s).
  if (!expl) return {text: 'Computing the attention map…', note: ''};
  if (expl.error) return {text: '<span style="color:#8a1f3a">' + esc(expl.error) + '</span>', note: ''};
  const short = S.ex.classes_short;
  let text = S.mode === 1 ? 'PyTorch FP32 checkpoint of M*, the reference of the ONNX FP32 file. Not class-specific.' :
    'From the PyTorch FP32 reference model, not from the INT8 model' + (S.mode === 2 ? ' nor the ONNX files' : '') + '. Not class-specific.';
  text += ' Computed in ' + expl.explanation_ms.toFixed(0) + ' ms.';
  let note = '';
  if (ready(cmp)) {
    // Shown when an ONNX output on screen differs from the PyTorch FP32 output of the model that draws the map.
    // The three outputs are named separately; the map itself is not class-specific.
    const shown = S.mode === 2 ? ['int8', 'fp32'] : [S.mode === 1 ? 'fp32' : 'int8'];
    const diff = shown.filter(k => cmp[k].class_index !== expl.fp32_class_index);
    if (diff.length) note = '<div class="note warn row" style="margin-top:12px;align-items:flex-start" role="status" id="mt-attn-diff">' + icon('alert', 18) +
      '<span><b>The models predict different classes.</b> ' +
      '<span class="out-list">PyTorch FP32: ' + esc(short[expl.fp32_class_index]) + ' · ONNX FP32: ' + esc(short[cmp.fp32.class_index]) +
      ' · ONNX INT8 dynamic: ' + esc(short[cmp.int8.class_index]) + '.</span> ' +
      'Attention rollout comes from the PyTorch FP32 model and is not class-specific.</span></div>';
  }
  return {text, note};
}

function viewer() {
  const ex = S.ex, item = S.user ? null : ex.examples[S.idx], expl = currentExpl(), cmp = currentCmp();
  const src = S.user ? S.user.src : item.src;
  let heat = '';
  if (S.overlay && expl && !expl.error) heat = '<div class="heat" id="mt-heat" style="opacity:' + S.opacity / 100 + '"><img class="pic" alt="" src="' + expl.overlay_src + '"></div>';
  else if (S.overlay && !expl) heat = '<div class="busy" aria-busy="true">Computing attention…<small>' + (S.explWarm ? '' : 'The first map loads the PyTorch model: a few seconds.') + '</small></div>';
  const label = S.user ? 'your image' : (item.label_short + ' sample, validation index ' + item.index);
  const frame = '<div class="frame" data-drop="1">' + (S.user && S.user.pending ? '<div class="sample"><div class="busy" aria-busy="true">Reading the image…</div></div>' :
    '<div class="sample" role="img" aria-label="' + esc(label + (S.overlay ? ' with attention overlay' : '')) + '"><img class="pic" alt="" src="' + src + '">' + heat + '</div>') +
    '<button type="button" class="nav-btn" style="left:10px" aria-label="Previous image" data-act="prev">' + icon('back') + '</button><button type="button" class="nav-btn" style="right:10px" aria-label="Next image" data-act="next">' + icon('next') + '</button>' +
    '<button type="button" class="upload-pill" data-act="upload" aria-label="Upload your own image">' + icon('upload', 15) + '<span>Upload image</span></button></div>';
  const slider = S.overlay && expl && !expl.error ? '<div class="row slider"><label for="mt-alpha">Overlay</label><input id="mt-alpha" type="range" min="0" max="100" value="' + S.opacity + '"><b>' + S.opacity + '%</b></div>' : '';
  let meta;
  if (S.user && !S.user.pending) {
    const s = S.user.source;
    meta = '<div class="line meta"><b>Your image · ' + esc(s.format) + ' · ' + s.width + ' × ' + s.height + ' px</b><span class="sub">' + (s.resized ? 'Resized to 64 × 64 px' : '64 × 64 px') + ' · RGB</span></div>';
  } else if (S.user) meta = '<div class="line meta"><b>Your image</b><span class="sub">Processed in memory</span></div>';
  else meta = '<div class="line meta"><div class="row" style="gap:8px"><b>PathMNIST · validation #' + item.index + '</b><span class="pill">' + esc(item.reason_text) + '</span></div><span class="sub">64 × 64 px · RGB · H&amp;E</span></div>';
  let title, text, note = '';
  if (S.overlay) {
    const a = attentionBlock(expl, cmp);
    title = '<h3 class="row" style="gap:6px">Attention rollout · PyTorch FP32<button type="button" class="info-btn" data-act="attention-info" aria-label="About attention maps">' + icon('info', 16) + '</button></h3>';
    text = a.text; note = a.note;
  } else {
    title = '<h3>Reference label</h3>';
    text = S.user ? 'None: user image without ground truth.' : esc(item.label_full);
  }
  let warn = '';
  if (S.user && !S.user.pending) {
    // Permanent notice for every user image (cannot be dismissed), then the heuristic checks.
    warn = '<div class="note user-note" style="margin-top:14px" role="note"><b class="row" style="gap:8px">' + icon('info', 17) + 'User-provided image</b>' +
      '<span style="display:block;margin-top:4px">This model was evaluated on PathMNIST histology images. Predictions on other image types may be unreliable, even at high confidence.</span></div>';
    warn += S.user.warnings && S.user.warnings.length ?
      '<div class="note warn" style="margin-top:10px"><b class="row" style="gap:8px">' + icon('alert', 17) + 'Input checks (heuristics, not an out-of-distribution detector)</b><ul class="warnlist">' +
        S.user.warnings.map(w => '<li>· ' + esc(w.text) + '</li>').join('') + '</ul></div>' :
      '<p class="compact" style="margin-top:10px">No heuristic warning. These checks are not an out-of-distribution detector, and the model always answers with one of the nine PathMNIST classes, whatever the image.</p>';
  }
  return '<section class="card viewer"><div class="line panelhead"><h2>Tissue viewer</h2>' + segment(['Original', 'Attention'], +S.overlay, 'view', 'Display') + '</div>' + frame + slider + meta +
    '<div class="hr"></div><div class="line" style="align-items:flex-start"><div>' + title + '<p class="compact">' + text + '</p></div><button type="button" class="outline" data-act="toggle-view">' + icon('eye', 17) + (S.overlay ? 'Original' : 'View attention') + '</button></div>' + note + warn + '</section>';
}

function modelCard() {
  const cards = S.ex.cards, cmp = currentCmp(), ok = ready(cmp), expl = currentExpl();
  const k = S.mode === 1 ? 'fp32' : 'int8', c = cards[k], both = S.mode === 2;
  const lat = both ? cards.int8.latency_p50_ms.value.toFixed(2) + ' / ' + cards.fp32.latency_p50_ms.value.toFixed(2) : c.latency_p50_ms.value.toFixed(2);
  const live = !ok ? '–' : both ? cmp.int8.inference_ms.toFixed(2) + ' / ' + cmp.fp32.inference_ms.toFixed(2) : cmp[k].inference_ms.toFixed(2);
  const T = both && cards.int8.temperature !== cards.fp32.temperature ? cards.int8.temperature.toFixed(4) + ' / ' + cards.fp32.temperature.toFixed(4) : c.temperature.toFixed(4);
  const ex = S.overlay && expl && !expl.error ? expl.explanation_ms.toFixed(0) + ' ms' : 'not requested';
  return '<section class="card"><div class="row">' + badge('layers') + '<div><h3>DeiT-Tiny · ' + (both ? 'Comparison' : VNAME[k]) + '</h3><small>Federated model · ' + c.n_clients + ' simulated clients</small></div></div><div class="hr"></div>' +
    '<div class="line" title="' + esc(c.temperature_source) + '"><small>Temperature</small><b>' + T + '</b></div>' +
    '<div class="line" style="margin-top:9px" title="' + esc(sourceText(c.latency_p50_ms)) + '"><small class="row" style="gap:4px">Median CPU inference' + (both ? ' · INT8 / FP32' : '') + '<button type="button" class="info-btn" data-act="latency-info" aria-label="What the latency values cover">' + icon('info', 14) + '</button></small><b>' + lat + ' ms</b></div>' +
    '<small style="display:block;margin-top:2px">Official E5 benchmark · ONNX inference only · Batch of 1</small>' +
    '<div class="line" style="margin-top:9px"><small>This prediction' + (both ? ' · INT8 / FP32' : '') + '</small><b>' + live + ' ms</b></div>' +
    '<div class="line" style="margin-top:4px"><small>This explanation · PyTorch FP32</small><b>' + ex + '</b></div>' +
    '<small style="display:block;margin-top:2px">Measured now on this computer · not a benchmark</small></section>';
}

function strip() {
  const ex = S.ex.examples;
  return '<div class="card strip"><div class="line"><h3>Validation samples</h3><div class="row"><small>' + (S.user ? 'Your image' : (S.idx + 1) + ' of ' + ex.length) + '</small>' +
    '<button type="button" class="outline hide-sm" data-act="upload">' + icon('upload', 16) + 'Upload image</button></div></div>' +
    '<div class="thumbs grid">' + ex.map((e, i) => '<button type="button" class="' + (!S.user && i == S.idx ? 'chosen' : '') + '" title="' + esc(e.label_short + ' · validation #' + e.index + ' · ' + e.reason_text) + '" aria-label="View sample ' + e.index + ', ' + esc(e.reason_text) + '"' + (!S.user && i == S.idx ? ' aria-current="true"' : '') + ' data-act="choose" data-i="' + i + '"><img class="pic" alt="" src="' + e.src + '"></button>').join('') + '</div>' +
    '<small style="display:block;margin-top:12px">Upload: PNG, JPEG, TIFF, BMP or WebP · max 10 MB · or drop it on the viewer · processed in memory, never stored.</small></div>';
}

function analysis() {
  const head = '<div class="line title"><div><h1>Image analysis</h1><p>Live ONNX predictions on ' + (S.ex ? S.ex.examples.length : 18) + ' validation samples or on your own image.</p></div>' + segment(['INT8 dynamic', 'FP32', 'Compare'], S.mode, 'mode', 'Model variant') + '</div>';
  if (S.loadError) return head + errorCard(S.loadError);
  if (!S.ex) return head + loading('Loading the models and the validation samples…');
  const err = S.uploadError ? '<div style="margin-bottom:14px" id="mt-upload-error">' + errorCard(S.uploadError) + '</div>' : '';
  return head + err + '<div class="grid view">' + viewer() + '<div class="grid details">' + predictionCard() + modelCard() + '</div></div>' + strip();
}

// ---------------------------------------------------------------- Edge AI (step 7.4)
// Test metrics (E5, Colab CPU, test split) never change with the selection; the session and the threads selectors
// change only the latency values, everywhere on the page (cards, bars, p95, speed-up, reduction, sources, limits).
const EDGE_KEY = 'meditrust.edge';
const dec = (v, d) => Number(v).toFixed(d);
const pctN = (v, d = 2) => (v * 100).toFixed(d) + '%';
const ppN = (v, d = 2) => (v * 100).toFixed(d);
const msN = v => Number(v).toFixed(2) + '\u00a0ms';
const mbN = b => (b / 1e6).toFixed(2) + '\u00a0MB';
const fmtKind = (v, kind) => v == null ? '—' : kind === 'pct' ? pctN(v) : kind === 'int' ? fmt(v) : kind === 'dec4' ? dec(v, 4) : dec(v, 5);
const THREADS = {t0: 'Automatic threads', t1: '1 thread'};
const srcTip = c => {
  if (!c || !c.source) return '';
  const s = c.source;
  return 'Source: ' + [s.file, s.field || (s.fields || []).join(', '), s.formula, s.qr0_cell && 'QR0 cell ' + s.qr0_cell, s.split, s.platform].filter(Boolean).join(' · ');
};
const fieldTip = (s, what) => 'Source (' + what + '): ' + s.file + ' · ' + s.field;
function edgeSession() { return S.edge.sessions.find(x => x.key === S.edgeSession) || S.edge.sessions[0]; }
function saveEdge() { try { sessionStorage.setItem(EDGE_KEY, JSON.stringify({session: S.edgeSession, threads: S.edgeThreads})); } catch (err) { /* not kept */ } }

function hbar(label, value, max, text, cls, tip) {
  const w = max > 0 ? Math.max(2, 100 * value / max) : 0;
  return '<div class="hrow" title="' + esc(tip || '') + '"><span class="hlabel">' + label + '</span><div class="htrack"><div class="hfill ' + cls + '" style="width:' + w.toFixed(2) + '%"></div></div><b>' + text + '</b></div>';
}

function cpuDetails(h) {
  const isa = [['AVX2', h.avx2], ['AVX-VNNI', h.avx_vnni], ['AVX512-VNNI', h.avx512_vnni]].filter(x => x[1]).map(x => x[0]).join(', ') || 'none recorded';
  return '<details class="cpu" title="' + esc('Source: ' + h.source.file + ' · hardware') + '"><summary>' + esc(h.cpu_short) + '</summary><small>' + esc(h.cpu_model) + '<br>' + h.logical_cores + ' logical / ' + h.physical_cores +
    ' physical cores<br>' + esc(isa) + '<br>ONNX Runtime ' + esc(h.onnxruntime) + '</small></details>';
}
const STATUS_LABEL = {reference: 'Reference', sensitivity: 'Sensitivity', separate: 'Second platform'};

function edgeView() {
  const ctrls = S.edge ? '<div class="ctrls">' + segment(S.edge.sessions.map(x => x.label), S.edge.sessions.findIndex(x => x.key === S.edgeSession), 'edge-session', 'Benchmark session') +
    segment(['Automatic threads', '1 thread'], S.edgeThreads === 't0' ? 0 : 1, 'edge-threads', 'Threads used for the latencies') + '</div>' : '';
  const head = '<div class="line title"><div><h1>Edge AI</h1><p>What changes when the same model runs in dynamic INT8?</p></div>' + ctrls + '</div>';
  if (S.loadError) return head + errorCard(S.loadError);
  if (!S.edge) return head + loading('Reading the archived E5 results and the QR0 table…');
  const e = S.edge, ses = edgeSession(), st = e.stability, n = st.n, th = S.edgeThreads, thName = THREADS[th];
  const l32 = ses.latency.fp32[th], l8 = ses.latency.int8[th], sp = ses.speedup[th].value;
  const kpis = [
    ['layers', 'Compression', dec(e.size.ratio.value, 2) + '×', pctN(e.size.reduction.value, 1) + ' smaller ONNX file', 'Derived: bytes FP32 / bytes INT8 (results/freeze.json, QR0 efficiency cells)'],
    ['clock', 'INT8 median', msN(l8.p50_ms), 'ONNX only · Batch 1 · ' + thName.toLowerCase(), fieldTip(l8.source_p50, 'p50') + ' · ' + ses.label + ' · not the latency of the application'],
    ['target', 'Class agreement', pctN(st.class_agreement.value), 'Predicted class changed for ' + fmt(st.class_changes.value) + ' of ' + fmt(n) + ' images', 'Source: ' + st.source + ' · E5 test split, ONNX FP32 vs INT8'],
    ['shield', 'Review changes', fmt(st.status_changes.value), pctN(st.status_changes.value / n) + ' of ' + fmt(n) + ' test images', 'Source: ' + st.source + ' · decisions at the frozen threshold τ, other images than the class changes']];
  const kpiHtml = '<div class="grid kpis">' + kpis.map(([ic, t, v, note, tip], i) => '<div class="card kpi" title="' + esc(tip) + '"><div class="row">' + badge(ic, i) + t + '</div><div class="big">' + v.replace(/(%|MB|ms|×)$/, '<em>$1</em>') + '</div><small>' + esc(note) + '</small></div>').join('') + '</div>';

  const maxB = Math.max(e.size.bytes_fp32, e.size.bytes_int8), maxL = Math.max(l32.p50_ms, l8.p50_ms);
  const foot = '<section class="card"><div class="panelhead"><h2>Inference footprint</h2><p>M* · FP32 vs dynamic INT8 · ' + esc(ses.label) + ' · ' + thName + '</p></div>' +
    '<div class="line sub-h"><h3>ONNX file size</h3><span class="pill">' + pctN(e.size.reduction.value, 1) + ' smaller</span></div>' +
    hbar('FP32', e.size.bytes_fp32, maxB, mbN(e.size.bytes_fp32), 'f32', srcTip(e.size.fp32)) + hbar('INT8', e.size.bytes_int8, maxB, mbN(e.size.bytes_int8), 'i8', srcTip(e.size.int8)) +
    '<div class="line sub-h" style="margin-top:22px"><h3>Median inference time</h3><span class="pill" title="' + esc(srcTip(ses.speedup[th])) + '">' + pctN(1 - 1 / sp, 1) + ' lower</span></div>' +
    hbar('FP32', l32.p50_ms, maxL, msN(l32.p50_ms), 'f32', fieldTip(l32.source_p50, 'p50')) + hbar('INT8', l8.p50_ms, maxL, msN(l8.p50_ms), 'i8', fieldTip(l8.source_p50, 'p50')) +
    '<div class="line p95"><small title="' + esc(fieldTip(l32.source_p95, 'FP32 p95') + ' | ' + fieldTip(l8.source_p95, 'INT8 p95')) + '">p95 · FP32 ' + msN(l32.p95_ms) + ' · INT8 ' + msN(l8.p95_ms) + '</small><small title="' + esc(srcTip(ses.speedup[th])) + '">FP32 / INT8 speed-up ×' + dec(sp, 2) + '</small></div>' +
    '<div class="hr"></div><p class="compact">Median of ' + fmt(e.bench.runs) + ' ONNX calls on ' + e.bench.n_images + ' validation images after ' + e.bench.warmup + ' warm-ups. Timing covers inference only and excludes preprocessing, the interface and attention maps.</p></section>';

  const nTest = e.performance[0].int8.cell.n;
  const rows = e.performance.filter(r => S.edgeAll || ['accuracy', 'macro_f1', 'ece', 'n_accepted', 'errors_accepted'].includes(r.key));
  const perf = '<section class="card"><div class="panelhead"><h2>Predictive performance</h2><p>E5 · Colab CPU · ' + fmt(nTest) + ' test images</p></div>' +
    '<table class="mtable"><thead><tr><th>Metric</th><th>FP32</th><th>INT8</th></tr></thead><tbody>' +
    rows.map(r => '<tr><td>' + esc(r.label) + '</td><td title="' + esc(srcTip(r.fp32)) + '">' + fmtKind(r.fp32.value, r.kind) + '</td><td class="i8c" title="' + esc(srcTip(r.int8)) + '">' + fmtKind(r.int8.value, r.kind) + '</td></tr>').join('') + '</tbody></table>' +
    '<button type="button" class="link" style="margin-top:10px" data-act="edge-all">' + (S.edgeAll ? 'Main metrics' : 'All metrics') + ' ' + icon('next', 13) + '</button>' +
    '<div class="hr"></div><p class="compact" title="ECE, NLL and AURC use the frozen temperature; accepted images use the threshold τ frozen for M*">The test metrics stay fixed when you change the session or the threads.</p></section>';

  const pd = e.paired.value;
  const ciPct = a => '95% CI [' + a.map(x => pctN(x)).join(', ') + ']';
  const ciPp = a => '95% CI [' + a.map(x => ppN(x)).join(', ') + '] pp';
  const net = st.net_change_accepted.value, inter = st.status_changes_with_class_change.value;
  const lead = net === 1 ? 'One more accepted image' : net === -1 ? 'One fewer accepted image' : (net > 0 ? '+' : '') + net + ' accepted images';
  const banner = '<div class="note row edge-banner" title="' + esc('Source: ' + st.source) + '">' + icon('info', 22) + '<span><b>' + lead + ' hides ' + fmt(st.status_changes.value) + ' changes.</b><br>Quantization moved ' + fmt(st.accepted_to_flagged.value) + ' images into review and ' + fmt(st.flagged_to_accepted.value) + ' out of review. ' +
    (inter === 0 ? 'All ' + fmt(st.status_changes.value) + ' kept the same predicted class.' : fmt(inter) + ' of them also changed class.') + ' The ' + fmt(st.class_changes.value) + ' class changes concern other images.</span></div>';

  const lat = (x, m, w) => '<span title="' + esc(fieldTip(x.latency[m][th]['source_' + w], m.toUpperCase() + ' ' + w)) + '">' + msN(x.latency[m][th][w + '_ms']) + '</span>';
  const platTable = '<div class="scroll-x plat-wrap"><table class="mtable plat"><thead><tr><th>Session</th><th>CPU</th><th>FP32 p50</th><th>FP32 p95</th><th>INT8 p50</th><th>INT8 p95</th><th>Speed-up</th></tr></thead><tbody>' +
    e.sessions.map(x => '<tr class="' + (x.key === ses.key ? 'sel' : '') + '"><td><b>' + esc(x.label) + '</b><br><span class="spill ' + x.status + '" title="' + esc(x.status_text) + '">' + STATUS_LABEL[x.status] + '</span></td>' +
      '<td>' + cpuDetails(x.hardware) + '</td><td>' + lat(x, 'fp32', 'p50') + '</td><td class="mut">' + lat(x, 'fp32', 'p95') + '</td><td class="i8c">' + lat(x, 'int8', 'p50') + '</td><td class="mut">' + lat(x, 'int8', 'p95') + '</td>' +
      '<td title="' + esc(srcTip(x.speedup[th])) + '">×' + dec(x.speedup[th].value, 2) + '</td></tr>').join('') + '</tbody></table></div>';
  const platCards = '<div class="plat-cards">' + e.sessions.map(x => '<div class="light pcard' + (x.key === ses.key ? ' sel' : '') + '"><div class="line"><b>' + esc(x.label) + '</b><span class="spill ' + x.status + '">' + STATUS_LABEL[x.status] + '</span></div>' + cpuDetails(x.hardware) +
    '<div class="pgrid"><span></span><small>p50</small><small>p95</small><small>FP32</small><b>' + lat(x, 'fp32', 'p50') + '</b><span>' + lat(x, 'fp32', 'p95') + '</span><small>INT8</small><b class="i8c">' + lat(x, 'int8', 'p50') + '</b><span>' + lat(x, 'int8', 'p95') + '</span></div>' +
    '<div class="line"><small>FP32 / INT8 speed-up</small><b title="' + esc(srcTip(x.speedup[th])) + '">×' + dec(x.speedup[th].value, 2) + '</b></div></div>').join('') + '</div>';
  const plat = '<section class="card"><div class="panelhead"><h2>CPU platforms</h2><p>Three sessions on two platforms · same ' + e.bench.n_images + ' validation images and ONNX files · batch 1 · ' + thName.toLowerCase() + '</p></div>' +
    platTable + platCards + '<p class="compact" style="margin-top:10px">Session 2 was designated as the local reference after the measurements; session 1 is a sensitivity analysis on the same PC; Colab CPU is the second platform, used for the test evaluation. The CPUs differ in instruction sets, cores and load: the table describes the differences and does not attribute them to one cause.</p></section>';

  const h = e.hypotheses.value;
  const trade = '<section class="card"><div class="panelhead"><h2>Quantization trade-off</h2><p>Paired comparison on the same ' + fmt(pd.n) + ' test images · ' + fmt(pd.n_boot) + ' bootstrap draws</p></div>' +
    '<div class="kv"><span>Macro-F1 loss (FP32 − INT8)</span><b>' + ppN(pd.macro_f1_loss.point) + '\u00a0pp</b><small>' + ciPp(pd.macro_f1_loss.ci95) + '</small></div>' +
    '<div class="kv"><span>Accuracy loss (FP32 − INT8)</span><b>' + ppN(pd.accuracy_loss.point) + '\u00a0pp</b><small>' + ciPp(pd.accuracy_loss.ci95) + '</small></div>' +
    '<div class="kv"><span>Prediction agreement</span><b>' + pctN(pd.agreement.point) + '</b><small>' + ciPct(pd.agreement.ci95) + '</small></div>' +
    '<div class="hr"></div><div class="kv"><span>H5a · size ratio ≥ 3 (point estimate)</span><b>×' + dec(h.H5a.ratio, 3) + '</b><span class="spill ' + (h.H5a.supported ? 'reference' : 'sensitivity') + '">' + (h.H5a.supported ? 'Supported' : 'Not supported') + '</span></div>' +
    '<div class="kv"><span>H5d · agreement &gt; 99% (point estimate)</span><b>' + pctN(h.H5d.agreement) + '</b><span class="spill ' + (h.H5d.supported ? 'reference' : 'sensitivity') + '">' + (h.H5d.supported ? 'Supported' : 'Not supported') + '</span></div>' +
    '<p class="compact" style="margin-top:10px">Pre-registered readings of E5; H5c (latency) is descriptive, without threshold or causal reading. pp = percentage points; intervals are image-level, one seed.</p></section>';

  const limits = '<section class="card limits"><div class="row" style="gap:12px">' + badge('flask', 3) + '<div><h2>Experimental conditions and limits</h2></div></div><ul>' +
    '<li><b>Two kinds of measurement.</b> Accuracy, calibration and review decisions come from the E5 test evaluation (Colab CPU, ' + fmt(nTest) + ' test images). Latencies come from the benchmark on ' + e.bench.n_images + ' validation images.</li>' +
    '<li><b>' + msN(l8.p50_ms) + ' (' + esc(ses.label) + ', ' + thName.toLowerCase() + ') is a median of ONNX inference only.</b> In the application, decoding, preprocessing, calibration, the interface and the optional attention map add time; the end-to-end latency of the application was not benchmarked.</li>' +
    '<li><b>Simulated edge.</b> CPU simulation without embedded hardware; confidence intervals are image-level, one seed per model (E5 limits: “' + esc(e.limits) + '”).</li>' +
    '<li><b>No transfer of other results.</b> Adversarial robustness (E4) and explanations (E6) were measured on the PyTorch FP32 models only; they say nothing about the INT8 graph.</li>' +
    '<li><b>Platform differences.</b> Live INT8 values in Image analysis can differ slightly from the archived Colab CPU values; no causal conclusion is drawn about instruction sets such as VNNI.</li></ul></section>';

  const footer = '<div class="line edge-foot"><small>E5 · ' + esc(ses.status_text) + ' · ' + thName + ' · CPU simulation</small><div class="row"><button type="button" class="link" data-act="edge-variants">All 8 ONNX variants ' + icon('next', 13) + '</button><button type="button" class="link" data-act="edge-sources">View sources ' + icon('next', 13) + '</button></div></div>';
  return head + kpiHtml + '<div class="grid edge-panels">' + foot + perf + '</div>' + banner + '<div class="grid edge-panels2">' + plat + trade + '</div>' + limits + footer;
}

function edgeModal(kind) {
  const e = S.edge, dlg = $('dialog');
  let title, body;
  if (kind === 'edge-variants') {
    title = 'E5 · the eight ONNX variants';
    const r18 = e.variants.find(v => v.method === 'dynamic' && v.int8_weight_share != null && v.int8_weight_share < 0.01);
    const qOps = v => v.method === 'fp32' ? '—' : Object.entries(v.quantized_ops || {}).map(([k, c]) => c + ' ' + k).join(', ') + (v.int8_weight_share != null ? ' · ' + pctN(v.int8_weight_share, v.int8_weight_share < 0.01 ? 2 : 1) + ' of weights' : '');
    body = '<p>Test metrics: E5, Colab CPU, ' + fmt(e.performance[0].int8.cell.n) + ' test images. Latency: ' + esc(e.variant_latency_reference) + ', median of ONNX inference only. M* is E2-DIR05-s0.</p>' +
      '<div class="scroll-x"><table class="srcs"><thead><tr><th>Variant</th><th>Method</th><th>Size</th><th>Quantized</th><th>Accuracy</th><th>Macro F1</th><th>p50</th></tr></thead><tbody>' +
      e.variants.map(v => '<tr title="' + esc(Object.values(v.source).join(' | ')) + '"><td><code>' + esc(v.run_id) + '</code></td><td>' + esc(v.method) + '</td><td>' + mbN(v.bytes) + '</td><td>' + esc(qOps(v)) + '</td><td>' + pctN(v.accuracy) + '</td><td>' + pctN(v.macro_f1) + '</td><td>' + msN(v.latency_p50_ms) + '</td></tr>').join('') + '</tbody></table></div>' +
      (r18 ? '<p class="compact"><b>' + esc(r18.run_id) + ' stays at ' + mbN(r18.bytes) + '.</b> Dynamic quantization of ONNX Runtime only covers MatMul and Gemm operations; in ResNet-18 this is the final layer only, i.e. ' + pctN(r18.int8_weight_share, 2) + ' of the weights. The convolutions stay in FP32.</p>' : '');
  } else {
    title = 'Edge AI · sources';
    const s2 = edgeSession(), th = S.edgeThreads;
    const rows = [['Compression ratio', e.size.ratio.source.formula + ' · ' + e.size.ratio.source.cells.join(', ')],
      ['Benchmark images', e.bench.n_images_source.file + ' · ' + e.bench.n_images_source.field + ' (' + e.bench.n_images_source.formula + ')']];
    e.performance.forEach(r => rows.push([r.label + ' (FP32 / INT8)', [r.fp32, r.int8].map(c => c.source.file + ' · ' + c.source.field).join(' | ')]));
    ['fp32', 'int8'].forEach(m => ['p50', 'p95'].forEach(w => rows.push([m.toUpperCase() + ' ' + w + ' · ' + s2.label + ' · ' + THREADS[th], s2.latency[m][th]['source_' + w].file + ' · ' + s2.latency[m][th]['source_' + w].field])));
    rows.push(['Speed-up · ' + s2.label, s2.speedup[th].source.file + ' · ' + s2.speedup[th].source.field]);
    e.sessions.forEach(x => rows.push(['CPU · ' + x.label, x.hardware.source.file + ' · hardware']));
    rows.push(['Decision stability', e.stability.source], ['Paired comparison and H5a/H5d', e.paired.source.file + ' · ' + e.paired.source.field + ' / hypotheses']);
    body = '<p>Every value is read from the published QR0 table or from the archived E5 JSON files; derived values give their formula.</p><table class="srcs"><tbody>' +
      rows.map(([a, b]) => '<tr><td>' + esc(a) + '</td><td><code>' + esc(b) + '</code></td></tr>').join('') + '</tbody></table>' +
      '<p class="compact">' + esc(e.provenance.e5_onnx.established) + '. ' + esc(e.provenance.e5_benchmark.established) + '.</p>';
  }
  dlg.className = 'wide';
  dlg.innerHTML = '<div class="line"><h2 id="mt-dlg-title">' + title + '</h2><button type="button" aria-label="Close" data-act="close-dlg">' + icon('cross') + '</button></div>' + body;
  if (!dlg.open) dlg.showModal();
}

// ---------------------------------------------------------------- Research spaces (not built in phase 7.0 / 7.1)
const SPACES = {
  federated: ['network', 2, 'How the simulated clients trained M* with FedAvg (E2).', ['Client partitions, IID and non-IID', 'Comparison with local and centralised training', 'Per-client and per-class results']],
  trust: ['shield', 3, 'Calibration, selective prediction, adversarial robustness and explanations (E3, E4, E6).', ['Reliability diagrams and risk–coverage curves', 'PGD robustness of the PyTorch models, not established for INT8', 'Faithfulness and stability of the explanations']],
  edge: ['chip', 1, 'Size, latency and fidelity of the quantised model (E5).', ['FP32 and INT8: size, latency and agreement', 'Colab CPU and local PC benchmarks, labelled separately', 'Decisions changed at the review threshold']]};

function placeholder() {
  const [ic, ci, sub, items] = SPACES[PAGE];
  return '<div class="line title"><div><h1>' + PAGE_TITLE + '</h1><p>' + sub + '</p></div></div>' +
    '<section class="card placeholder">' + badge(ic, ci) + '<div><span class="pill">Planned · later step of phase 7</span><h2 style="margin-top:12px">This space is not built yet</h2>' +
    '<p style="margin-top:6px">It will read every value from the archived JSON files of results/, with its source. No result is shown here in this prototype.</p><ul>' + items.map(t => '<li>' + t + '</li>').join('') + '</ul>' +
    '<a class="btn primary" href="/analysis">Go to image analysis ' + icon('arrow', 17) + '</a></div></section>';
}

// ---------------------------------------------------------------- Dialogs
function fmtSourceValue(v) {
  if (typeof v === 'number') return String(+v.toPrecision(6));
  if (v && typeof v === 'object' && 'mean' in v) return 'mean ' + (+v.mean.toPrecision(4)) + (v.ci95 ? ', 95% CI [' + v.ci95.map(x => +x.toPrecision(4)).join(' ; ') + ']' : '') + (v.n ? ', n = ' + v.n : '');
  return String(v);
}

async function modal(kind) {
  root.classList.remove('open');
  const dlg = $('dialog');
  if ((kind === 'sources' || kind === 'coverage') && !S.ov) {
    const r = await call('overview_data');
    if (!r.error) S.ov = r;
  }
  const o = S.ov;
  let title, parts = [], wide = false;
  if (kind === 'about') {
    title = 'About MediTrust';
    parts = ['This research prototype runs the frozen M* models (DeiT-Tiny trained with FedAvg on PathMNIST) on this computer with ONNX Runtime. Predictions are computed live; no image is sent to an external service and no image is stored.',
      'Confidence is calibrated with the frozen temperature. Predictions below the review threshold are flagged for expert review. The model can make mistakes even at high confidence, and it always answers with one of the nine PathMNIST classes, even for an unrelated image.',
      'Attention maps are computed by the FP32 PyTorch model and are not class-specific. They do not describe the INT8 model.',
      'Research use only. Not for clinical use.'];
  } else if (kind === 'attention') {
    title = 'About attention maps';
    const a = S.ex && S.ex.attention, d = a && a.paired_25.value;
    parts = ['<b>Source.</b> The map is computed by the PyTorch FP32 checkpoint of M* (E2-DIR05-s0), never by the ONNX files. With INT8 selected, it describes the FP32 reference model, not the quantised model that made the prediction.',
      '<b>Not class-specific.</b> Attention rollout follows the attention from the class token to the image patches through all layers. The map is the same whatever class is predicted or asked about.',
      '<b>Attention is not causal attribution.</b> A bright region is where the model attends; it does not show that this region caused the prediction.',
      '<b>No medical validation.</b> The highlighted regions were not reviewed by pathologists and must not be read as the location of a lesion or of a tissue type.'];
    if (d) parts.push('<b>E6 deletion test.</b> On ' + fmt(a.n_images.value) + ' test images, deleting the 25 % most-attended pixels lowered the calibrated probability of the predicted class <i>less</i> than deleting random pixels (paired difference ' +
      (+d.mean.toFixed(3)) + ', 95 % CI [' + d.ci95.map(x => +x.toFixed(3)).join(' ; ') + ']). Hypothesis H6a is ' + (a.h6a_supported.value ? 'supported' : '<b>not supported</b>') + ' for M*.');
    if (a) parts.push('<small>' + esc(sourceText(a.h6a_supported)) + '</small>');
  } else if (kind === 'latency') {
    title = 'Latency values';
    const c = S.ex && S.ex.cards, sc = c && c.int8.benchmark_scope;
    parts = ['<b>Median CPU inference</b> is the official E5 benchmark median, measured on the local PC (session 2): ONNX Runtime CPU, batch of 1, ' +
      (sc ? sc.runs.value + ' timed runs after ' + sc.warmup.value + ' warm-up runs on ' + sc.n_images + ' validation images, ONNX Runtime default threads' : 'see Data sources') +
      '. Only session.run is timed: it excludes image decoding and resizing, the conversion to the model input, calibration, the interface, the network and the explanation.',
      '<b>This prediction</b> is one session.run measured now on this computer, with the same scope: the image is already converted before the timer starts, and calibration happens after it stops. One run is not a benchmark and varies with the machine load.',
      '<b>This explanation</b> is the time of the attention rollout of the PyTorch FP32 model, measured separately. It excludes the one-time loading of the PyTorch model.'];
    if (c) parts.push('<small>' + esc(sourceText(c.int8.latency_p50_ms)) + '</small>');
  } else if (kind === 'coverage') {
    title = 'Prediction coverage';
    if (o) {
      const c = o.cards[VKEY[S.ref]];
      parts = ['The review threshold τ = ' + o.tau.value + ' was frozen on the validation split (E3) for a target coverage of ' + pct(o.tau_target_coverage.value, 0) + '. It is unchanged for INT8.',
        'With ONNX ' + VNAME[VKEY[S.ref]] + ', ' + fmt(c.n_flagged.value) + ' of ' + fmt(o.n_test.value) + ' test images fall below the threshold and are flagged for expert review.',
        esc(sourceText(c.coverage))];
    } else parts = ['The archived results could not be read.'];
  } else {
    title = 'Data sources'; wide = true;
    parts = ['PathMNIST from MedMNIST (Yang et al.), CC BY 4.0. The validation samples are PathMNIST validation images selected by a deterministic rule (scripts/build_examples.py); no test image is used by the application.',
      'Image analysis computes predictions now, on this computer. Local INT8 results can differ slightly from the archived Colab CPU values because the processors differ. Explanations come from the FP32 PyTorch checkpoint.'];
    if (o) parts.push('<table class="srcs"><thead><tr><th>Value</th><th>Variant</th><th>Shown</th><th>Source file and field</th><th>Platform · split</th></tr></thead><tbody>' +
      o.sources.map(r => '<tr><td>' + esc(r.metric) + '</td><td>' + esc(r.variant) + '</td><td>' + esc(fmtSourceValue(r.value)) + '</td><td><code>' + esc(r.file) + '</code><br><code>' + esc(r.field) + '</code></td><td>' + esc([r.platform, r.split].filter(x => x && x !== '—').join(' · ')) + '</td></tr>').join('') + '</tbody></table>');
    parts.push('<a href="https://github.com/An4ss3/MediTrust/tree/c07b4c8a1fb7699f67ddbd3ff37c6e7a89f8325f/results" target="_blank" rel="noopener noreferrer">Research archive ↗</a> &nbsp; <a href="https://medmnist.com/" target="_blank" rel="noopener noreferrer">MedMNIST ↗</a> &nbsp; <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener noreferrer">CC BY 4.0 ↗</a>');
  }
  dlg.className = wide ? 'wide' : '';
  dlg.innerHTML = '<div class="line"><h2 id="mt-dlg-title">' + title + '</h2><button type="button" aria-label="Close" data-act="close-dlg">' + icon('cross') + '</button></div>' +
    parts.map(t => t.startsWith('<table') || t.startsWith('<a') ? '<div style="margin:15px 0">' + t + '</div>' : '<p>' + t + '</p>').join('');
  if (!dlg.open) dlg.showModal();
}

// ---------------------------------------------------------------- Session state (this tab only)
// Kept in sessionStorage: the selected variant, the Compare flag and the example position. Never an image, a file
// name or a result. sessionStorage is cleared when the tab is closed.
const VIEW_KEY = 'meditrust.view';
function loadView() {
  try { const v = JSON.parse(sessionStorage.getItem(VIEW_KEY) || '{}'); return v && typeof v === 'object' ? v : {}; } catch (e) { return {}; }
}
function saveView(patch) {
  try {
    const v = Object.assign(loadView(), patch), out = {};
    if (v.variant === 'int8' || v.variant === 'fp32') out.variant = v.variant;
    out.compare = v.compare === true;
    if (Number.isInteger(v.sample) && v.sample >= 0 && v.sample < 1000) out.sample = v.sample;
    sessionStorage.setItem(VIEW_KEY, JSON.stringify(out));
  } catch (e) { /* storage disabled: the choice is simply not kept */ }
}

// ---------------------------------------------------------------- Data loading
// Every answer is checked against the current selection before it is shown, so a slow answer for a previous image
// or a previous upload can never replace the result of the image now displayed.
const inflight = {cmp: {}, expl: {}};
async function loadPrediction(i) {
  if (S.cmp[i] || inflight.cmp[i]) return;
  inflight.cmp[i] = true;
  const r = await call('compare_example', i);
  delete inflight.cmp[i];
  S.cmp[i] = r;
  if (!S.user && S.idx === i) { render(); announce(r); }
}
async function loadExplanation() {
  if (S.user) {
    if (S.user.expl || S.user.pending || S.user.explPending) return;
    const u = S.user;
    u.explPending = true;
    const r = await call('explain_upload', u.dataUrl);
    u.explPending = false;
    if (!r.error) S.explWarm = true;
    if (S.user === u) { u.expl = r; render(); }
    return;
  }
  const i = S.idx;
  if (S.expl[i] || inflight.expl[i]) return;
  inflight.expl[i] = true;
  const r = await call('explain_example', i);
  delete inflight.expl[i];
  if (!r.error) S.explWarm = true;
  S.expl[i] = r;
  if (!S.user && S.idx === i) render();
}
function announce(cmp) {
  if (!ready(cmp)) return;
  const live = $('#mt-live');
  if (S.mode === 2) live.textContent = 'INT8: ' + cmp.int8.class_full + ', ' + STATUS_WORD(cmp.int8) + ', ' + cmp.int8.confidence_display + '. FP32: ' + cmp.fp32.class_full + ', ' + STATUS_WORD(cmp.fp32) + ', ' + cmp.fp32.confidence_display + '.';
  else { const p = cmp[S.mode === 1 ? 'fp32' : 'int8']; live.textContent = 'Prediction ' + p.class_full + ', ' + STATUS_WORD(p) + ', confidence ' + p.confidence_display; }
}
function choose(i) {
  const n = S.ex.examples.length;
  S.user = null; S.uploadError = null; S.uid++;
  S.idx = (i + n) % n; S.all = false;
  // A failed request is not kept: choosing the image again retries it.
  if (S.cmp[S.idx] && S.cmp[S.idx].error) delete S.cmp[S.idx];
  if (S.expl[S.idx] && S.expl[S.idx].error) delete S.expl[S.idx];
  saveView({sample: S.idx});
  render(); loadPrediction(S.idx);
  if (S.overlay) loadExplanation();
}
async function handleFile(file) {
  if (!file || PAGE !== 'analysis' || !S.ex) return;
  S.uploadError = null;
  if (file.size > MAX_BYTES) { S.uploadError = 'The file is larger than 10 MB.'; render(); return; }
  const uid = ++S.uid;
  S.user = {pending: true}; S.overlay = false; render();
  let dataUrl;
  try {
    dataUrl = await new Promise((res, rej) => { const r = new FileReader(); r.onload = () => res(r.result); r.onerror = rej; r.readAsDataURL(file); });
  } catch (e) { if (uid === S.uid) { S.user = null; S.uploadError = 'The browser could not read this file.'; render(); } return; }
  const r = await call('analyze_upload', dataUrl);
  if (uid !== S.uid) return;                       // another image was chosen meanwhile: drop this answer
  if (r.error) { S.user = null; S.uploadError = r.error; render(); loadPrediction(S.idx); return; }
  // The image lives only in this variable (memory of this tab); it is dropped when another image is chosen.
  S.user = {dataUrl, compare: r.compare, src: r.preview_src, warnings: r.warnings, source: r.source, expl: null};
  render(); announce(r.compare);
}

// ---------------------------------------------------------------- Events
root.addEventListener('click', e => {
  const t = e.target.closest('[data-act]');
  if (!e.target.closest('aside,.mobile')) root.classList.remove('open');
  if (!t) return;
  const act = t.dataset.act, i = +t.dataset.i;
  if (act === 'open-menu') { root.classList.add('open'); e.stopPropagation(); }
  else if (act === 'close-menu') root.classList.remove('open');
  else if (act === 'about' || act === 'sources' || act === 'coverage') modal(act);
  else if (act === 'attention-info') modal('attention');
  else if (act === 'edge-variants' || act === 'edge-sources') edgeModal(act);
  else if (act === 'edge-session') { S.edgeSession = S.edge.sessions[i].key; saveEdge(); render(); }
  else if (act === 'edge-threads') { S.edgeThreads = i ? 't1' : 't0'; saveEdge(); render(); }
  else if (act === 'edge-all') { S.edgeAll = !S.edgeAll; render(); }
  else if (act === 'latency-info') modal('latency');
  else if (act === 'close-dlg') $('dialog').close();
  else if (act === 'ref') { S.ref = i; saveView({variant: VKEY[i], compare: false}); render(); }
  else if (act === 'mode') { S.mode = i; saveView(i === 2 ? {compare: true} : {variant: VKEY[i], compare: false}); render(); announce(currentCmp()); }
  else if (act === 'view') { S.overlay = !!i; render(); if (S.overlay) loadExplanation(); }
  else if (act === 'toggle-view') { S.overlay = !S.overlay; render(); if (S.overlay) loadExplanation(); }
  else if (act === 'all') { S.all = !S.all; render(); }
  else if (act === 'choose') choose(i);
  else if (act === 'retry') choose(S.idx);
  else if (act === 'atlas') saveView({sample: i});
  else if (act === 'prev') choose(S.user ? S.idx : S.idx - 1);
  else if (act === 'next') choose(S.user ? S.idx : S.idx + 1);
  else if (act === 'upload') { const f = $('#mt-file'); f.value = ''; f.click(); }
});
root.addEventListener('input', e => {
  if (e.target.id !== 'mt-alpha') return;
  S.opacity = +e.target.value;
  const h = $('#mt-heat'); if (h) h.style.opacity = S.opacity / 100;
  e.target.nextElementSibling.textContent = S.opacity + '%';
});
root.addEventListener('change', e => { if (e.target.id === 'mt-file') { handleFile(e.target.files[0]); e.target.value = ''; } });
root.addEventListener('dragover', e => { const f = e.target.closest('[data-drop]'); if (f) { e.preventDefault(); f.classList.add('drag'); } });
root.addEventListener('dragleave', e => { const f = e.target.closest('[data-drop]'); if (f) f.classList.remove('drag'); });
root.addEventListener('drop', e => { const f = e.target.closest('[data-drop]'); if (f) { e.preventDefault(); f.classList.remove('drag'); handleFile(e.dataTransfer.files[0]); } });
// A click on the dimmed backdrop closes the dialog (the dialog box itself fills its own rectangle).
root.addEventListener('mousedown', e => { const d = $('dialog'); if (d && d.open && e.target === d) { const r = d.getBoundingClientRect(); if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) d.close(); } });
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') root.classList.remove('open');
  if (PAGE !== 'analysis' || !S.ex || $('dialog').open || ['range', 'text', 'file'].includes(e.target.type)) return;
  if (e.key === 'ArrowRight') choose(S.user ? S.idx : S.idx + 1);
  if (e.key === 'ArrowLeft') choose(S.user ? S.idx : S.idx - 1);
});

// Test hook for the local visual checks (Playwright): read-only access to the tab state and the renderer.
root.__mt = {state: S, render};

// ---------------------------------------------------------------- Start
const VIEW = loadView();
S.ref = VIEW.variant === 'fp32' ? 1 : 0;
S.mode = VIEW.compare ? 2 : S.ref;
shell();
render();
if (PAGE === 'edge') {
  call('edge_data').then(r => {
    if (r.error) { S.loadError = r.error; render(); return; }
    S.edge = r;
    let saved = {};
    try { saved = JSON.parse(sessionStorage.getItem(EDGE_KEY) || '{}') || {}; } catch (err) { saved = {}; }
    S.edgeSession = r.sessions.some(x => x.key === saved.session) ? saved.session : r.default_session;
    S.edgeThreads = saved.threads === 't1' ? 't1' : 't0';
    render();
  });
}
if (PAGE === 'overview') {
  call('overview_data').then(r => { if (r.error) S.loadError = r.error; else S.ov = r; render(); });
} else if (PAGE === 'analysis') {
  call('examples_data').then(r => {
    if (r.error) { S.loadError = r.error; render(); return; }
    S.ex = r;
    const q = parseInt(new URLSearchParams(window.location.search).get('sample'), 10);
    if (Number.isInteger(q) && q >= 0 && q < r.examples.length) S.idx = q;
    else if (Number.isInteger(VIEW.sample) && VIEW.sample < r.examples.length) S.idx = VIEW.sample;
    saveView({sample: S.idx});
    render(); loadPrediction(S.idx);
  });
}
