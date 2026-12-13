/* Section 02 (Sam), "Do existing models keep the text?": the photo/model slider, the two charts,
   the video switch and the video table. Scores come from assets/baselines/data.js (BASELINE_DATA). */
{
const D = BASELINE_DATA;
const DIR = 'assets/baselines/';
const REALTIME = 0.05;  // 50 ms per frame, 20 fps
const STYLE_NAMES = {black_zigzag: 'Black zigzag', pink_zigzag: 'Pink zigzag'};
const $ = id => document.getElementById(id);
const fmtSec = s => s < 1 ? Math.round(s * 1000) + ' ms' : s + ' s';
const isFast = s => s <= REALTIME;
const dot = s => `<i class="bl-dot ${isFast(s) ? 'rt' : 'slow'}" aria-hidden="true"></i>`;

/* tooltip, same look as the rest of the page */
const tip = document.createElement('div');
tip.className = 'tip';
document.body.appendChild(tip);
function showTip(x, y, html) {
  tip.innerHTML = html;
  tip.style.left = Math.min(x + 14, innerWidth - 270) + 'px';
  tip.style.top = (y + 14) + 'px';
  tip.style.opacity = 1;
}
const hideTip = () => { tip.style.opacity = 0; };

function styleButtons(box, current) {
  let html = '';
  for (const s in STYLE_NAMES) {
    html += `<button type="button" data-s="${s}" aria-pressed="${s === current}"><img src="${DIR}style_${s}.jpg" alt="">${STYLE_NAMES[s]}</button>`;
  }
  box.innerHTML = html;
}

/* ---------- photo / model slider ---------- */
let style = 'black_zigzag', model = 'magenta';

function drawCompare() {
  const m = D.crops[style].find(c => c.id === model);
  $('blAfter').src = `${DIR}crop_${model}_${style}.jpg`;
  $('blAfter').alt = `${m.name} output, ${STYLE_NAMES[style]} style`;
  $('blTagR').textContent = m.name;
  let html = '';
  for (const c of D.crops[style]) {
    html += `<button type="button" data-m="${c.id}" aria-pressed="${c.id === model}">${dot(c.sec)}${c.name}` +
      `<small>text ${c.text.toFixed(2)} · ${fmtSec(c.sec)}</small></button>`;
  }
  $('blModels').innerHTML = html;
  $('blReadout').innerHTML = `<b>${m.name}</b>: text accuracy ${m.text.toFixed(2)} (photo ${D.original_text.toFixed(2)}), ` +
    `style ${m.style.toFixed(2)}, ${fmtSec(m.sec)} per image${isFast(m.sec) ? ', real time' : ''}. ` +
    `Scores are the ${STYLE_NAMES[style].toLowerCase()} average over 24 views.`;
}

$('blSlide').addEventListener('input', () => $('blWipe').style.setProperty('--x', $('blSlide').value + '%'));
$('blModels').addEventListener('click', e => {
  const b = e.target.closest('button');
  if (!b) return;
  model = b.dataset.m;
  drawCompare();
  document.querySelector(`#blModels [data-m="${model}"]`).focus();
});
$('blStyles').addEventListener('click', e => {
  const b = e.target.closest('button');
  if (!b) return;
  style = b.dataset.s;
  styleButtons($('blStyles'), style);
  drawCompare();
});
styleButtons($('blStyles'), style);
drawCompare();

/* ---------- charts ---------- */
const NS = 'http://www.w3.org/2000/svg';
// where each model's name sits next to its dot: [dx, dy, text-anchor]
const LAB_A = {magenta: [-10, 4, 'end'], aesfa: [10, 4, 'start'], samam: [10, 4, 'start'], stylegallery: [-10, 4, 'end'],
  flux2klein: [10, 4, 'start'], qwenimage21: [10, 4, 'start'], qie2511: [-10, -6, 'end'], qie2509: [-10, 15, 'end'], telestylev2: [-10, 10, 'end']};
const LAB_B = {magenta: [10, 4, 'start'], aesfa: [10, 4, 'start'], samam: [-10, 4, 'end'], stylegallery: [-10, 4, 'end'],
  flux2klein: [-10, 4, 'end'], qwenimage21: [-10, 17, 'end'], qie2511: [-10, -8, 'end'], qie2509: [0, 22, 'middle'], telestylev2: [-10, 15, 'end']};

function el(tag, attrs, parent, text) {
  const n = document.createElementNS(NS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (text !== undefined) n.textContent = text;
  parent.appendChild(n);
  return n;
}

function drawChart(svg, kind) {
  svg.innerHTML = '';
  const W = svg.clientWidth, H = svg.clientHeight;
  const L = 42, R = 14, T = 14, B = 40;
  const y = v => T + (1 - v) * (H - T - B);
  let x, ticks;
  if (kind === 'a') {
    const lo = -0.01, hi = 0.27;
    x = v => L + (v - lo) / (hi - lo) * (W - L - R);
    ticks = [[0, '0'], [0.05, '.05'], [0.1, '.10'], [0.15, '.15'], [0.2, '.20'], [0.25, '.25']];
  } else {
    const lo = Math.log10(0.008), hi = Math.log10(120);
    x = v => L + (Math.log10(v) - lo) / (hi - lo) * (W - L - R);
    ticks = [[0.01, '10 ms'], [0.1, '0.1 s'], [1, '1 s'], [10, '10 s'], [100, '100 s']];
    el('rect', {x: x(0.008), y: T, width: x(REALTIME) - x(0.008), height: H - T - B, class: 'band-rt'}, svg);
    el('text', {x: x(0.008) + 6, y: y(0) - 8, class: 'band-label'}, svg, 'real time');
  }
  const ax = el('g', {class: 'axis'}, svg);
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    el('line', {x1: L, x2: W - R, y1: y(v), y2: y(v), class: 'gl'}, ax);
    el('text', {x: L - 8, y: y(v) + 4, 'text-anchor': 'end'}, ax, v.toFixed(2));
  }
  for (const [v, t] of ticks) el('text', {x: x(v), y: H - B + 20, 'text-anchor': 'middle'}, ax, t);
  el('text', {x: W - R, y: H - 3, 'text-anchor': 'end'}, ax, kind === 'a' ? 'style strength (CLIP) →' : 'seconds per image, log →');

  // the unstylised photo (named in the legend below the charts)
  el('line', {x1: L, x2: W - R, y1: y(D.original_text), y2: y(D.original_text), class: 'ref'}, svg);
  if (kind === 'a') el('circle', {cx: x(0), cy: y(D.original_text), r: 5, class: 'orig'}, svg);

  const lab = kind === 'a' ? LAB_A : LAB_B;
  for (const m of D.image_models) {
    const cx = x(kind === 'a' ? m.style : m.sec), cy = y(m.text);
    const cls = isFast(m.sec) ? 'rt' : 'slow';
    el('circle', {cx, cy, r: 6.5, class: cls}, svg);
    const [dx, dy, anchor] = lab[m.id];
    el('text', {x: cx + dx, y: cy + dy, 'text-anchor': anchor, class: 'lab ' + cls}, svg, m.name);
    const info = `text ${m.text.toFixed(2)} · style ${m.style.toFixed(2)} · ${fmtSec(m.sec)} per image`;
    const hit = el('circle', {cx, cy, r: 16, class: 'hit', tabindex: 0, 'aria-label': `${m.name}: ${info}`}, svg);
    const html = `<b>${m.name}</b><br>${info}${isFast(m.sec) ? '<br>real time' : ''}`;
    hit.addEventListener('pointerenter', e => showTip(e.clientX, e.clientY, html));
    hit.addEventListener('pointermove', e => showTip(e.clientX, e.clientY, html));
    hit.addEventListener('pointerleave', hideTip);
    hit.addEventListener('focus', () => { const r = hit.getBoundingClientRect(); showTip(r.right, r.top, html); });
    hit.addEventListener('blur', hideTip);
  }
}
const drawCharts = () => { drawChart($('blChartA'), 'a'); drawChart($('blChartB'), 'b'); };
const chartObserver = new ResizeObserver(drawCharts);
chartObserver.observe($('blChartA'));
chartObserver.observe($('blChartB'));

/* ---------- video ---------- */
// app.js plays every .vid-card video while it is on screen; here we only switch the file.
let vstyle = 'pink_zigzag';
$('blVStyles').addEventListener('click', e => {
  const b = e.target.closest('button');
  if (!b) return;
  vstyle = b.dataset.s;
  styleButtons($('blVStyles'), vstyle);
  const vid = $('blVid');
  vid.poster = `${DIR}compare_${vstyle}.jpg`;
  vid.src = `${DIR}compare_${vstyle}.mp4`;
  vid.play().catch(() => {});
});
styleButtons($('blVStyles'), vstyle);

const NOTES = {
  ditto: 'Reads only a style description, not the style image. Red texture repaints the whole frame (0.00).',
  sveet: 'Outlines each character so it survives, but the strokes change from frame to frame.',
  telestyle_video: 'Copies its first frame: text survives only where it survived there.',
  bernini13b: 'Paints over the whole sign; 5 of 7 styles score 0.00.',
  magenta_frames: 'Text is gone in every style. Flicker is low only because nothing is readable.',
  stylemaster: 'Turns characters into blocky fake glyphs, with weak style.'
};
const best = Math.max(...D.video.map(v => v.text));
let rows = `<tr class="ref"><td>Original clip</td><td>${D.original_video_text.toFixed(2)}</td><td>–</td>` +
  `<td>${D.original_flip.toFixed(2)}</td><td>–</td><td class="why">Reference. Its top line is cut by the frame edge, so OCR flickers a little.</td></tr>`;
for (const v of D.video) {
  rows += `<tr><td>${v.name}</td><td class="${v.text === best ? 'best' : ''}">${v.text.toFixed(2)}</td><td>${v.style.toFixed(2)}</td>` +
    `<td>${v.flip.toFixed(2)}</td><td>${fmtSec(v.sec)}</td><td class="why">${NOTES[v.id]}</td></tr>`;
}
$('blVRows').innerHTML = rows;

/* ---------- takeaway numbers ---------- */
const byId = id => D.image_models.find(m => m.id === id);
const aes = byId('aesfa'), mag = byId('magenta'), qwen = byId('qwenimage21');
const times = Math.round(qwen.sec / REALTIME);
$('blStats').innerHTML =
  `<div class="stat"><b>${aes.text.toFixed(2)}</b><span>AesFA text accuracy<br><small>${fmtSec(aes.sec)} per image, the more readable real-time model; the photo scores ${D.original_text.toFixed(2)}</small></span></div>` +
  `<div class="stat"><b>${mag.text.toFixed(2)}</b><span>Magenta text accuracy<br><small>${fmtSec(mag.sec)} per image and the strongest style of the nine; almost nothing left to read</small></span></div>` +
  `<div class="stat"><b>${times}×</b><span>over the 50 ms budget<br><small>Qwen-Image-2.1 keeps the text (${qwen.text.toFixed(2)}) but takes ${fmtSec(qwen.sec)} per image</small></span></div>`;
}
