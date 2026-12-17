export const $ = (s) => document.querySelector(s);
export const ico = (key, size = 18) =>
  `<svg width="${size}" height="${size}" class="ic" aria-hidden="true"><use href="icons.svg#${key}"/></svg>`;
export const esc = (t) =>
  String(t ?? '').replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
  );
export const num = (x, d = 3) =>
  x == null || !Number.isFinite(+x) ? '—' : Number(x).toFixed(d).replace('.', ',');
export const pct = (x, d = 1) => (x == null ? '—' : num(x * 100, d) + '%');
export const pair = (a) => a?.map((x) => num(x)).join('  /  ') || '—';
export const img = (x) =>
  typeof x == 'string' && /^data:image\/(?:png|jpeg);base64,[A-Za-z0-9+/=]+$/.test(x) ? x : '';
export const button = (id, label, key, cls = '') =>
  `<button type="button" id="${id}" class="${cls}">${key ? ico(key) : ''}${label}</button>`;
export const options = (items, selected) =>
  items
    .map((i) => `<option value="${esc(i)}" ${i === selected ? 'selected' : ''}>${esc(i)}</option>`)
    .join('');
export function values(t) {
  if (!t) return [];
  const s = atob(t.data);
  return new Float32Array(Uint8Array.from(s, (c) => c.charCodeAt(0)).buffer);
}
export const info = (a, b) => `<div class="info"><span>${a}</span><b>${b}</b></div>`;
export const line = (label, value) =>
  `<div class="barrow"><span>${label}</span><div class="bar"><i class="${value < 0 ? 'negative' : ''}" style="left:${50 + Math.min(0, value * 50)}%;width:${Math.abs(value) * 50}%"></i></div><strong>${num(value)}</strong></div>`;
export const S = { cat: {}, v: {}, page: 0, busy: false, zoom: 1, block: '', input: null, baseline: null };
export const model = () => (S.v.mode == 'replay' ? S.v.init.model : S.v.model);
export const source = () =>
  S.v.mode === 'live' ? 'Trực tiếp' : S.v.mode === 'replay' ? 'Phát lại' : 'Chưa có phiên';
let timer;
export function message(msg, err = false) {
  let el = $('#message');
  el.hidden = false;
  el.className = err ? 'error' : '';
  el.textContent = msg;
  clearTimeout(timer);
  timer = setTimeout(() => (el.hidden = true), err ? 9500 : 3700);
}
export async function api(url, data) {
  const res = await fetch(
    url,
    data === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'X-C23': 'studio', 'Content-Type': 'application/json' },
          body: data instanceof File ? data : JSON.stringify(data),
        },
  );
  const json = await res.json();
  if (!res.ok) throw Error(json.error || 'Không kết nối được với máy chủ.');
  return json;
}
export function popup(heading, html) {
  const d = $('#inspect');
  d.innerHTML = `<div class="row"><h2>${heading}</h2><button aria-label="Đóng">${ico('x')}</button></div>${html}`;
  d.querySelector('button').onclick = () => d.close();
  d.showModal();
}
export const stepLabel = () => (S.v.snap ? `t = ${S.v.snap.t} → ${S.v.snap.t + 1}` : 'Quan sát đầu');
export function spark(vals, w = 240, h = 45) {
  if (!vals.length) return '';
  const max = Math.max(...vals),
    min = Math.min(...vals);
  return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" class="spark"><path d="M0 ${h - 3}H${w}" stroke="var(--line)"/><polyline stroke="currentColor" fill="none" vector-effect="non-scaling-stroke" stroke-width="2" points="${vals.map((x, i) => [(i * w) / Math.max(1, vals.length - 1), h - 4 - ((h - 8) * (x - min)) / (max - min || 1)].join(',')).join(' ')}"/></svg>`;
}
