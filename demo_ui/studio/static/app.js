import {
  S,
  $,
  ico,
  button,
  api,
  options,
  num,
  pct,
  esc,
  img,
  source,
  model,
  message,
  info,
  stepLabel,
  popup,
} from './common.js';
import { visual, wireVisual } from './visual.js';
import { tools, wireTools, clearTools } from './tools.js';

const pages = [
  ['Thiết lập', 'Thiết lập môi trường', 'sliders-horizontal'],
  ['Mô phỏng', 'Mô phỏng 3D', 'video'],
  ['Quan sát', 'Thu nhận và tiền xử lý', 'scan-eye'],
  ['World Model', 'Cập nhật trạng thái RSSM', 'network'],
  ['Cầu nối c23', 'Trạng thái điều khiển c23', 'rows-3'],
  ['Actor–Critic', 'Quyết định của Actor', 'brain-circuit'],
  ['Safety Shield', 'Kiểm tra và thực thi lệnh', 'shield-check'],
  ['Thử đầu vào', 'Thử nghiệm đầu vào', 'flask-conical'],
  ['Phát lại', 'Bản ghi hành trình', 'history'],
  ['Đối chứng', 'Thống kê và đối chứng', 'chart-no-axes-combined'],
  ['Hướng dẫn', 'Hướng dẫn trình diễn', 'book-open'],
];
const presets = [
  ['Đường thưa', 10000, 0.1, 0],
  ['Đường đông', 10000, 0.2, 0],
  ['Có tai nạn', 10050, 0.2, 0.25],
  ['Tùy chỉnh', 10000, 0.1, 0],
];
const defaults = {
  seed: 10000,
  density: 0.1,
  accident: 0,
  shield: true,
  device: 'cpu',
  rng: 0,
  horizon: 1400,
  record: false,
  repeat: 5,
  random: false,
  wm: '',
};
let cfg = { ...defaults },
  preset = 0,
  waiting = '',
  latest = 0;
const on = (id, fn) => {
  const el = document.getElementById(id);
  if (el) el.onclick = fn;
};
const small = (id, icon, label, dis = false) =>
  `<button id="${id}" aria-label="${label}" title="${label}" ${dis ? 'disabled' : ''}>${ico(icon, 19)}</button>`;
const field = (name, txt, control) =>
  `<label class="field" for="${name}"><span>${txt}</span>${control}</label>`;
const numeric = (key, min, max) =>
  `<input id="${key}" type="number" min="${min}" max="${max}" required value="${cfg[key]}">`;
const toggle = (key, txt) =>
  `<label class="toggle"><input type="checkbox" role="switch" id="${key}" ${cfg[key] ? 'checked' : ''}><i></i>${txt}</label>`;
function setup() {
  let { init, health, mode, model: m } = S.v;
  const a = init?.cfg,
    c = S.cat;
  const locked = mode === 'live',
    off = c.replay || !c.models?.length || !c.torch;
  const slide = (id, label) =>
    field(
      id,
      label,
      `<div class="range"><input id="${id}" type="range" min="0" max="1" step="0.01" value="${cfg[id]}"><output>${num(cfg[id], 2)}</output></div>`,
    );
  const review = locked
    ? `<img src="${img(S.v.snap?.scene || init.scene)}" alt="Khung hình MetaDrive hiện tại">`
    : '<img src="route.svg" alt="Minh họa xe và các làn đường">';
  return `<div class="setup layout">
 <section class="paper setupform">
 <div class="row"><h2>Kịch bản</h2>${button('defaults', 'Mặc định', 'rotate-ccw', 'flat')}</div>
 <form id="settings"><fieldset ${locked ? 'disabled' : ''}>
 <div class="segments">${presets.map(([label], i) => `<button type="button" data-preset="${i}" aria-pressed="${i == preset}">${label}</button>`).join('')}</div>
 <div class="fields"><div>${field('seed', 'Mã bản đồ (seed)', numeric('seed', 0, 2147483646))}</div>${toggle('random', 'Chọn ngẫu nhiên')}</div>
 <div class="fields">${slide('density', 'Mật độ giao thông')}${slide('accident', 'Xác suất tai nạn')}</div>
 <hr>
 <h2>Mô hình điều khiển</h2>
 <div class="fields checkfields">${field('checkpoint', 'Checkpoint Actor–Critic', `<select id="checkpoint" required>${c.models?.length ? options(c.models, cfg.checkpoint) : '<option value="">Chưa có checkpoint</option>'}</select>`)}
 ${field('device', 'Thiết bị', `<select id="device"><option value="cpu">CPU</option><option value="cuda" ${cfg.device === 'cuda' ? 'selected' : ''} ${health && !health.cuda ? 'disabled' : ''}>CUDA</option></select>`)}</div>
 <div class="fields">${toggle('shield', 'Safety Shield')}${toggle('record', 'Lưu hành trình')}</div>
 <details id="advanced"><summary>Thiết lập thêm</summary><div class="fields thirds">
 ${field('horizon', 'Giới hạn bước', numeric('horizon', 1, 5000))}${field('repeat', 'Nhịp mỗi lệnh', numeric('repeat', 1, 20))}${field('rng', 'Seed hệ thống', numeric('rng', 0, 2147483647))}</div>
 ${field('wm', 'World Model rời · chỉ dùng khi checkpoint thiếu WM', `<select id="wm"><option value="">Đã nhúng trong checkpoint</option>${options(c.models || [], cfg.wm)}</select>`)}
 </details></fieldset></form>
 <div class="actions">${locked ? button('live', 'Xem mô phỏng', 'video', 'primary') : button('validate', 'Xác thực', 'circle-check') + button('init', 'Khởi tạo', 'box') + button('start', 'Bắt đầu', 'play', 'primary')}</div>
 </section>
 <section class="paper setupview"><div class="preview">${review}<span>${locked ? 'Camera trình chiếu' : 'Minh họa cấu hình'}</span></div>
 <div class="system"><div class="row"><h2>${locked ? 'Cấu hình đang chạy' : 'Trạng thái hệ thống'}</h2>${button('probe', 'Kiểm tra', 'refresh-cw', 'flat')}</div>
 ${locked ? info('Bản đồ · Số khối', esc(a.seed) + ' · ' + esc(a.map)) + info('Mật độ · Xác suất tai nạn', num(a.density, 2) + ' · ' + num(a.accident, 2)) + info('Giới hạn · Nhịp/lệnh', esc(a.horizon) + ' · ' + esc(a.repeat)) + info('Thời gian mô phỏng', num(a.dt, 2) + ' s/bước') + info('Safety Shield', a.shield ? 'Đang bật' : 'Đã tắt') : info(ico('cpu') + ' Bộ xử lý', health ? esc(health.gpu || 'CPU · Không có CUDA') : 'CPU · Chưa dò GPU') + info(ico('monitor-check') + ' MetaDrive', c.simulator ? (health?.panda ? 'Có Panda3D' : 'Đã cài') : 'Chưa cài') + info(ico('hard-drive') + ' Checkpoint', m ? 'Đã nạp · ' + esc(m.sha.slice(0, 8)) : c.models?.length + ' tệp .pt') + info(ico('box') + ' Môi trường', c.replay ? 'Chỉ phát lại' : 'Chưa khởi tạo')}
 <div class="hint" id="hint">${off ? '<a href="#p9">Mở bản ghi trên CPU</a>. Chế độ trực tiếp cần PyTorch, MetaDrive và checkpoint c23.' : locked ? 'Đã lấy cấu hình trực tiếp từ MetaDrive. Dừng phiên để thay đổi.' : m ? 'Đã nạp ' + esc(m.name) + ' · ' + esc(m.device) : 'Khởi tạo để xem bản đồ thật trước khi xe di chuyển.'}</div>
 </div></section></div>`;
}
function setupEvents() {
  const form = $('#settings');
  if (!form) return;
  const live = S.v.mode === 'live';
  function edited() {
    preset = 3;
    document
      .querySelectorAll('[data-preset]')
      .forEach((b) => b.setAttribute('aria-pressed', b.dataset.preset == 3));
  }
  function read() {
    for (const f of form.elements) {
      if (!f.id) continue;
      cfg[f.id] =
        f.type === 'checkbox'
          ? f.checked
          : f.type === 'number' || f.type === 'range'
            ? f.valueAsNumber
            : f.value;
    }
    $('#seed').disabled = cfg.random;
  }
  read();
  form.oninput = (e) => {
    const el = e.target;
    read();
    if (el.type === 'range') el.nextElementSibling.value = num(el.value, 2);
    if (['random', 'density', 'accident', 'seed'].includes(el.id)) edited();
    if (['device', 'wm', 'checkpoint'].includes(el.id))
      $('#hint').textContent = 'Thiết lập đã đổi. Xác thực lại lựa chọn trước khi khởi tạo.';
  };
  form.onsubmit = (e) => e.preventDefault();
  document.querySelectorAll('[data-preset]').forEach(
    (b) =>
      (b.onclick = () => {
        preset = +b.dataset.preset;
        if (preset !== 3) {
          const [, seed, density, accident] = presets[preset];
          Object.assign(cfg, { seed, density, accident, random: false });
        }
        draw();
      }),
  );
  $('#defaults').disabled = live;
  on('defaults', () => {
    cfg = { ...defaults };
    preset = 0;
    draw();
  });
  on('live', () => go(1));
  $('#probe').disabled = S.cat.replay || !S.cat.torch;
  on('probe', async () => {
    await cmd('status', {}, 'Đang kiểm tra PyTorch và GPU');
    draw();
  });
  for (const id of ['validate', 'init', 'start']) {
    const b = $('#' + id);
    if (!b) continue;
    b.disabled = !S.cat.models?.length || S.cat.replay || !S.cat.torch;
    b.onclick = async () => {
      read();
      if (!form.reportValidity()) return;
      if (cfg.random) cfg.seed = 10000;
      const open = id !== 'validate';
      if (open && !S.cat.simulator) throw Error('Chưa cài MetaDrive. Xem trang Hướng dẫn.');
      if (!S.v.health) await cmd('status', {}, 'Kiểm tra thiết bị');
      await cmd(
        open ? 'open' : 'load',
        { ...cfg, play: id === 'start' },
        open ? 'Đang dựng cảnh MetaDrive' : 'Đang xác thực dữ liệu và trọng số',
      );
      if (open) go(1);
      else {
        draw();
        message('Đã nạp mô hình c23. Cấu hình hợp lệ.');
      }
    };
  }
}
function shell() {
  const { mode, init, playing, health, snap: r, model: m } = S.v;
  document.querySelectorAll('nav a').forEach((a, i) => a.classList.toggle('active', i === S.page));
  $('#title').textContent = pages[S.page][1];
  $('#source').innerHTML =
    `<i class="dot ${mode}"></i>${source()}${init ? ' <span>·</span> Seed ' + esc(init.cfg.seed) : ''}`;
  $('#computer').innerHTML =
    `${ico('cpu', 19)}<div>${mode === 'replay' ? 'Replay · CPU' : m ? esc(m.device.toUpperCase()) + ' · c23' : health?.cuda ? 'CUDA khả dụng' : 'Máy cục bộ'}<small>${mode === 'replay' ? 'Đọc bản ghi' : m ? esc(m.sha.slice(0, 10)) : 'Chạy ngoại tuyến'}</small></div>`;
  $('#overview').hidden = !r || S.page < 1 || S.page > 6;
  $('#back').disabled = !S.page;
  $('#next').disabled = S.page === pages.length - 1;
  const end = mode === 'live' && r?.done,
    off = mode === 'idle';
  const status =
    waiting ||
    (off ? 'Chưa khởi tạo' : playing ? 'Đang chạy' : end ? 'Kết thúc' : !r ? 'Sẵn sàng' : 'Tạm dừng');
  const signature = [mode, playing, !!end, S.v.speed, !!r, waiting, init?.episode].join('/');
  if ($('#transport').dataset.sig !== signature) {
    $('#transport').dataset.sig = signature;
    $('#transport').innerHTML =
      `<div class="mini"><img id="thumb" alt=""><div><b>${esc(status)}</b><small id="clock"></small></div></div>
  <div class="transport-controls">
   ${small('reset', 'rotate-ccw', 'Chạy lại cùng kịch bản', off)}
   <button id="play" class="primary" ${off || end ? 'disabled' : ''}>${ico(playing ? 'pause' : 'play', 17)}${playing ? 'Tạm dừng' : r ? 'Tiếp tục' : 'Bắt đầu'}</button>
   ${small('step', 'step-forward', 'Chạy một bước', off || playing || end)}${small('stop', 'square', 'Dừng và giải phóng', off && !m)}
  </div><div class="tempo"><span>Tốc độ</span><select aria-label="Tốc độ mô phỏng" id="speed">${[0.25, 0.5, 1, 2].map((k) => `<option value="${k}" ${k === S.v.speed ? 'selected' : ''}>${String(k).replace('.', ',')}×</option>`).join('')}</select></div>`;
    on('play', () => cmd(S.v.playing ? 'pause' : 'play'));
    on('step', () => cmd('step'));
    on('reset', async () => {
      if (S.v.playing) await cmd('pause');
      await cmd('reset', {}, 'Khởi động lại');
      draw();
    });
    on('stop', async () => {
      await cmd('stop', {}, 'Đang đóng');
      await refresh();
      draw();
    });
    $('#speed').onchange = (e) => cmd('speed', { value: +e.target.value });
  }
  const src = img(r?.scene || r?.image || init?.scene);
  $('#thumb').hidden = !src;
  if (src) $('#thumb').src = src;
  $('#clock').textContent = off ? 'Điều khiển mô phỏng' : r ? stepLabel() : 't = 0 · Chưa phát lệnh';
  $('#transport').classList.toggle('waiting', !!waiting);
  if (mode === 'replay') $('#step').disabled = playing || S.v.index + 1 >= S.v.count;
}
function draw() {
  if (!S.cat.models) return;
  shell();
  const pane = $('#stage');
  const prev = pane.scrollTop;
  pane.innerHTML = S.page === 0 ? setup() : S.page >= 7 ? tools() : visual();
  if (!S.page) setupEvents();
  else if (S.page >= 7) wireTools({ cmd, go, refresh });
  else wireVisual();
  pane.scrollTop = prev;
}
function apply(data, force = false) {
  if (!data || data.rev < latest || (data.rev === latest && !force)) return;
  const old = S.v;
  latest = data.rev;
  S.v = data;
  if (data.playing && !old.playing && $('#inspect').open) $('#inspect').close();
  if (data.error && old.error !== data.error) message(data.error, true);
  if (old.init?.episode !== data.init?.episode || old.model?.sha !== data.model?.sha) {
    clearTools();
    S.block = '';
  }
  if (
    !force &&
    [0, 7, 8, 9, 10].includes(S.page) &&
    old.mode === data.mode &&
    old.init?.episode === data.init?.episode
  ) {
    shell();
    if (S.page === 0 && data.mode === 'live' && data.snap?.scene && $('.preview img'))
      $('.preview img').src = img(data.snap.scene);
    if (S.page === 8 && $('#seek') && data.mode === 'replay') {
      $('#seek').value = data.index;
      $('#seekLabel').textContent = stepLabel();
      if ($('#replayPhoto'))
        $('#replayPhoto').src = img(data.snap?.scene || data.snap?.top || data.snap?.image);
    }
    return;
  }
  draw();
}
async function cmd(key, data = {}, label = '') {
  if (S.busy) throw Error('Lệnh trước đang được xử lý.');
  S.busy = true;
  waiting = label;
  if (label) {
    shell();
    $('main').setAttribute('aria-busy', 'true');
  }
  try {
    const out = await api('/cmd/' + key, data);
    const v = await api('/view');
    apply(v, true);
    return out;
  } finally {
    S.busy = false;
    waiting = '';
    $('main').removeAttribute('aria-busy');
    shell();
  }
}
async function poll() {
  let lost = false;
  while (true) {
    try {
      const compact = (S.page === 1 || S.page === 0 || S.page > 7) && S.v.playing ? 1 : 0;
      const v = await api('/view?after=' + latest + '&compact=' + compact);
      if (lost) {
        latest = 0;
        lost = false;
        await refresh();
        draw();
      }
      if (v && !S.busy) {
        if (!compact || [0, 1, 8, 9, 10].includes(S.page) || !v.playing) apply(v);
      }
      await new Promise((f) => setTimeout(f, 35));
    } catch (e) {
      if (!lost) message('Mất kết nối với Demo. Đang kết nối lại…', true);
      lost = true;
      await new Promise((f) => setTimeout(f, 1200));
    }
  }
}
async function refresh() {
  S.cat = await api('/catalog');
}
function go(i) {
  if (i < 0 || i >= pages.length) return;
  location.hash = 'p' + (i + 1);
}
async function navigate() {
  const n = Number(location.hash.slice(2)) - 1;
  S.page = pages[n] ? n : 0;
  S.zoom = 1;
  S.block = '';
  document.body.classList.remove('showrail');
  $('#stage').scrollTop = 0;
  if ($('#inspect').open) $('#inspect').close();
  if (S.v.snap && !S.v.snap.trace && S.v.playing) apply(await api('/view'), true);
  else draw();
}
async function start() {
  $('#nav').innerHTML = pages
    .map(
      ([name, , icon], i) =>
        `${i === 7 ? '<div class="caption">Công cụ</div>' : ''}<a href="#p${i + 1}">${ico(icon, 19)}<span>${name}</span>${i < 7 ? '<small>' + String(i + 1).padStart(2, '0') + '</small>' : ''}</a>`,
    )
    .join('');
  for (const [id, k] of Object.entries({
    menu: 'menu',
    back: 'chevron-left',
    next: 'chevron-right',
    full: 'maximize',
  }))
    $('#' + id).innerHTML = ico(k);
  on('menu', () => document.body.classList.toggle('showrail'));
  on('full', () =>
    document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen(),
  );
  on('overview', () => {
    const r = S.v.snap,
      m = model();
    if (!r?.trace || !m) {
      message('Cần bản ghi Studio để xem sơ đồ.', true);
      return;
    }
    if (S.v.playing) {
      message('Tạm dừng để xem một thời điểm cố định.');
      return;
    }
    const dims = m.h + m.g * m.classes;
    popup(
      'Một bước điều khiển · ' + stepLabel(),
      `<p>Chọn khối để mở trang tương ứng. Dữ liệu thuộc phiên đang dừng.</p>
  <div class="overview">
   <a href="#p3">Ảnh + 23 số đo<small>Quan sát t</small></a><b>→</b>
   <a href="#p4">Encoder<small>eₜ · ${m.embedding} chiều</small></a><b>→</b>
   <a href="#p4">RSSM<small>hₜ, zₜ · ${dims} chiều</small></a>
   <b>↓</b><span></span><span></span><span></span><b>↓</b>
   <a href="#p5">Cầu nối c23<small>23 số đo trực tiếp</small></a><b>→</b>
   <a class="merge" href="#p6">Ghép đặc trưng riêng cho mỗi mạng<small>${dims + 23} đầu vào Actor · ${dims + m.critic_dim} đầu vào Critic</small></a>
   <span></span><span></span><b>↓</b><span></span><b>↓</b>
   <a href="#p7">Thực thi<small>${S.v.init.cfg.shield ? 'Qua Shield' : 'Tắt Shield'}</small></a><b>←</b>
   <a href="#p6">Actor<small>Mạng + quy tắc</small></a><span></span>
   <a class="aux" href="#p6">Critic<small>Chỉ phân tích</small></a>
  </div><p>RSSM cập nhật h từ h, z và lệnh thực thi trước. Posterior kết hợp h mới với eₜ để lấy zₜ. ${m.critic_dim ? 'Actor và Critic chuẩn hóa c23 riêng.' : 'Chỉ Actor nhận thêm c23.'} Critic không chọn lệnh.</p>
  ${info('Lệnh trước', r.trace.prev.map((x) => num(x, 4)).join(' / '))}${info('Thực thi · đưa về bước sau', r.action_executed.map((x) => num(x, 4)).join(' / '))}`,
    );
    $('#inspect')
      .querySelectorAll('a')
      .forEach((a) => (a.onclick = () => $('#inspect').close()));
  });
  on('back', () => go(S.page - 1));
  on('next', () => go(S.page + 1));
  window.onhashchange = navigate;
  window.onkeydown = (e) => {
    if (
      e.altKey ||
      e.metaKey ||
      e.ctrlKey ||
      e.target.closest('input,select,textarea,button,dialog,summary') ||
      $('#inspect').open
    )
      return;
    if (e.key === 'ArrowRight') go(S.page + 1);
    if (e.key === 'ArrowLeft') go(S.page - 1);
    if (e.code === 'Space') {
      e.preventDefault();
      $('#play').click();
    }
    if (e.key === '.') $('#step').click();
  };
  await refresh();
  S.v = await api('/view');
  latest = S.v.rev;
  await navigate();
  poll();
}
window.addEventListener('unhandledrejection', (e) => {
  const stack = String(e.reason?.stack || '');
  if (/(chrome|moz|edge|safari)-extension:\/\//i.test(stack)) return;
  if (stack && /https?:\/\//i.test(stack) && !stack.includes(location.origin)) return;
  message(e.reason?.message || String(e.reason), true);
});
start();
