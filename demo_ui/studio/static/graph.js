import { S, $, ico, button, values, num, img, pair, model, info, esc, popup } from './common.js';

// Node coordinates are in a fixed diagram space. Edges identify actual inputs,
// including parallel branches, not the order of the presentation pages.
function graph(r) {
  const t = r.trace,
    m = model(),
    wh = m.g + ' × ' + m.classes;
  const stats = (k) => t.tensors[k].shape.slice(1).join(' × ');
  const z = m.g * m.classes,
    lat = m.h + z;
  const rgb = img(r.image);
  const node = (id, x, y, name, shape, desc, eq, data, kind = 0) => ({
    id,
    x,
    y,
    name,
    shape,
    desc,
    eq,
    data,
    kind,
  });
  const pre = [
    node(
      'rgb',
      90,
      90,
      'Camera',
      r.raw_info.shape.join(' × '),
      'MetaDrive tạo ảnh qua rgb_camera. Khung 3D theo đuôi chỉ dành cho người xem. Ảnh dưới đây giữ thứ tự kênh gốc của bộ đệm.',
      'image → khung cuối',
      rgb,
    ),
    node(
      'bytes',
      290,
      90,
      'Chọn khung',
      'uint8 · HWC',
      'Bỏ trục stack, nhân 255 nếu camera xuất số thực trong [0, 1], chặn và ép kiểu. Không có phép resize trong policy.',
      'H × W × C × 1 → H × W × C',
      rgb,
    ),
    node(
      'pixels',
      490,
      90,
      'Đổi trục',
      '1 × 3 × 64 × 64',
      'Chuyển sang float32, hoán vị kênh lên trước, thêm chiều lô và chia 255.',
      'x = uint8 / 255',
      rgb,
    ),
    node(
      'state',
      290,
      222,
      'Xe + tuyến',
      '19 số đo',
      'Mã hóa trạng thái xe và hai điểm dẫn đường. Xem từng thành phần ở Cầu nối c23.',
      '9 + 5 + 5',
      r.state.slice(0, 19),
      1,
    ),
    node(
      'lidar',
      490,
      222,
      'Lân cận',
      '4 đặc trưng',
      'Wrapper tính khoảng cách, tốc độ tương đối, lệch ngang và nguy cơ giao cắt trong hệ trục xe. Khi thiếu mục tiêu, mỗi đặc trưng dùng giá trị mặc định theo mã.',
      'c[19:23]',
      r.state.slice(19),
      1,
    ),
    node(
      'encoder',
      738,
      149,
      'Encoder',
      m.embedding + ' chiều',
      'CNN nhận ảnh. MLP nhận đủ 23 số đo chưa chuẩn hóa theo Actor. Ghép hai đầu ra theo trục đặc trưng.',
      'eₜ = [P(CNN(xₜ)), MLP(cₜ)]',
      t.tensors.embedding,
    ),
  ];
  const wm = [
    node(
      'old',
      95,
      95,
      'Lịch sử',
      'zₜ₋₁ · aₜ₋₁',
      'Trải phẳng z rồi ghép lệnh đã thực thi, kể cả thay đổi của Shield. Khi reset, mỗi nhóm z chọn lớp 0, h và lệnh trước bằng 0.',
      '[vec(zₜ₋₁), aₜ₋₁] ∈ ℝ' + sup(z + 2),
      t.tensors.z0,
      1,
    ),
    node(
      'transition',
      302,
      95,
      'Chiếu đầu vào',
      stats('transition'),
      'Một lớp tuyến tính và ReLU đưa lịch sử về đầu vào GRU.',
      'uₜ = ReLU(W [vec(zₜ₋₁), aₜ₋₁] + b)',
      t.tensors.transition,
    ),
    node(
      'h0',
      302,
      245,
      'Bộ nhớ trước',
      stats('h0'),
      'Bộ nhớ từ bước liền trước. Giữ nguyên khi dừng để phân tích.',
      'hₜ₋₁',
      t.tensors.h0,
      1,
    ),
    node(
      'h',
      506,
      95,
      'GRUCell',
      stats('h'),
      'Bộ nhớ xác định nhận đầu vào đã chiếu và h cũ. Ảnh hiện tại đi vào hậu nghiệm qua nhánh dưới.',
      'hₜ = GRUCell(uₜ, hₜ₋₁)',
      t.tensors.h,
    ),
    node(
      'prior',
      737,
      73,
      'Prior',
      wh,
      'Phân phối dự báo từ bộ nhớ, chưa nhìn ảnh hiện tại. Hai nhánh prior và posterior cùng đọc h. Giá trị hiển thị là logits.',
      'ℓᵖ = prior_net(hₜ)',
      t.tensors.prior,
      2,
    ),
    node(
      'embedding',
      95,
      245,
      'Encoder',
      stats('embedding'),
      'Ảnh qua CNN và phép chiếu, 23 số đo qua MLP. Đầu ra hai nhánh ghép thành embedding.',
      'eₜ = [e ảnh, e số đo]',
      t.tensors.embedding,
    ),
    node(
      'posterior',
      506,
      245,
      'Posterior',
      wh,
      'Hậu nghiệm ghép h mới với phần embedding dùng cho phân loại rồi dự báo logits theo nhóm.',
      'ℓᑫ = posterior_net([hₜ, eₜ[:' + m.used + ']])',
      t.tensors.posterior,
    ),
    node(
      'z',
      737,
      245,
      'Trạng thái z',
      wh,
      'Mỗi hàng chọn lớp có xác suất cao nhất. Actor nhận cả h và z. Chỉ số lớp không có đơn vị vật lý.',
      'zₜ = one_hot(argmax softmax(ℓᑫ))',
      t.tensors.z,
    ),
  ];
  const ac = [
    node(
      'latent',
      85,
      76,
      'RSSM',
      lat + ' chiều',
      'Nối bộ nhớ xác định và biến phân loại đã trải phẳng.',
      '[hₜ, vec(zₜ)]',
      t.tensors.features ? values(t.tensors.features).slice(0, lat) : [],
    ),
    node(
      'control',
      85,
      228,
      'Số đo cₜ',
      '23 chiều',
      'Nhánh quan sát tách trực tiếp từ wrapper, đi song song với RSSM. ' +
        (m.critic_dim ? 'Actor và Critic chuẩn hóa riêng.' : 'Chỉ Actor nhận nhánh này.'),
      'cₜ = [19 số đo, 4 đặc trưng]',
      r.state,
      1,
    ),
    node(
      'features',
      305,
      76,
      'Ghép Actor',
      stats('features'),
      'Nối đặc trưng RSSM với c23 chuẩn hóa. Riêng Actor chặn bốn giá trị cuối sau chuẩn hóa.',
      'x = [hₜ, vec(zₜ), c̃ₜ]',
      t.tensors.features,
    ),
    node(
      'critic_input',
      305,
      228,
      'Ghép Critic',
      stats('critic_input'),
      m.critic_dim
        ? 'Đọc riêng đầu vào mạng đánh giá. Critic không áp dụng bước chặn ±2,5 của Actor.'
        : 'Critic của checkpoint này chỉ nhận h và z từ RSSM.',
      m.critic_dim ? '[hₜ, vec(zₜ), (cₜ − μᵥ) / σᵥ]' : '[hₜ, vec(zₜ)]',
      t.tensors.critic_input,
      2,
    ),
    node(
      'raw',
      520,
      76,
      'MLP Actor',
      '4 đầu ra',
      'Lớp ẩn dùng ELU. Hai đầu ra cho trung bình và hai tham số cho độ lệch chuẩn. Khi chạy xác định, Actor không lấy mẫu từ phân phối.',
      m.hidden.join(' → '),
      t.raw,
    ),
    node(
      'critic',
      520,
      228,
      'Critic · phân tích',
      num(t.critic),
      'Tính bổ sung sau khi chọn lệnh. Đây là ước lượng giá trị trên thang huấn luyện symlog, không phải thưởng thật hoặc xác suất an toàn.',
      'MLP · ' + m.critic_hidden.join(' → '),
      [t.critic],
      2,
    ),
    node(
      'net',
      745,
      76,
      'Lệnh mạng',
      'Lái · Ga/phanh',
      'Biến đổi trung bình theo checkpoint rồi dùng tanh và đổi về miền hành động. Điểm này ở trước các quy tắc c23.',
      ({ tanh: 'μ = 2 tanh(u / 2)', clamp: 'μ = clip(u, −2, 2)', identity: 'μ = u' }[m.transform] ||
        m.transform) + ' · a = b + s tanh(μ)',
      t.net,
    ),
    node(
      'actor',
      745,
      228,
      'Actor c23',
      '2 lệnh',
      'Ba điều kiện kiểm tra số đo gốc trước khi chuyển lệnh sang Safety Shield nếu bật.',
      'aᴬ = rules(a, cₜ)',
      t.actor,
      1,
    ),
  ];
  if (S.page === 2)
    return [
      pre,
      [
        [0, 1],
        [1, 2],
        [2, 5],
        [3, 5, 1],
        [4, 5],
      ],
    ];
  if (S.page === 3)
    return [
      wm,
      [
        [0, 1],
        [1, 3],
        [2, 3],
        [3, 4],
        [5, 6, 1],
        [3, 6],
        [6, 7],
      ],
    ];
  return [
    ac,
    [
      [0, 2],
      [1, 2],
      [0, 3],
      ...(m.critic_dim ? [[1, 3]] : []),
      [2, 4],
      [3, 5],
      [4, 6],
      [6, 7],
    ],
  ];
}
const sup = (n) =>
  String(n)
    .split('')
    .map((x) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[x])
    .join('');
const arr = (d) => (d?.shape ? values(d) : Array.from(d || []));
function tile(n) {
  let out = '',
    front = ['#dce9fa', '#ffedcc', '#ece6fa'][n.kind],
    side = ['#85a7d0', '#d6a35b', '#aea0cf'][n.kind];
  const picture = typeof n.data === 'string';
  const a = picture ? [] : arr(n.data);
  const max = Math.max(0.0001, ...a.map(Math.abs));
  const size = a.length >= 256 ? 12 : a.length >= 24 ? 8 : Math.min(a.length, 6),
    rows = Math.min(6, Math.ceil(a.length / size));
  for (let i = 0; i < (picture || a.length > 100 ? 3 : 1); i++) {
    out += `<g transform="translate(${-31 + i * -4},${-47 + i * 4})"><rect x="7" y="-6" width="73" height="47" rx="3" fill="${front}" stroke="${side}"/>
  <path d="M0 0L7-6H80L73 0M73 0L80-6V41L73 47Z" fill="${side}"/>
  <rect width="73" height="47" rx="3" fill="${front}" stroke="${side}"/></g>`;
  }
  let body = '';
  if (picture)
    body = `<image href="${n.data}" x="-38" y="-38" width="71" height="45" preserveAspectRatio="xMidYMid slice"/>`;
  else
    for (let i = 0; i < Math.min(a.length, size * rows); i++) {
      const gap = 63 / size,
        h = 37 / rows;
      const sign = a[i] === 0 ? 'neutral' : a[i] < 0 ? 'negative' : 'positive';
      body += `<rect x="${(a.length > 100 ? -34 : -26) + (i % size) * gap}" y="${(a.length > 100 ? -34 : -42) + Math.floor(i / size) * h}" width="${gap - 1.1}" height="${h - 1.1}" rx=".8" fill="var(--${sign})" opacity="${0.15 + (0.85 * Math.abs(a[i])) / max}"/>`;
    }
  return out + body;
}
function edge(a, b, via) {
  const x = a.x + 58,
    y = a.y - 20,
    u = b.x - 50,
    v = b.y - 20;
  if (a.x === b.x) return `M${a.x} ${a.y + 57}V${b.y - 63}`;
  if (via)
    return `M${x} ${a.y - 19} L${a.x + 73} ${a.y - 19} Q${a.x + 84} ${a.y - 19} ${a.x + 84} ${a.y - 5} V${a.y + 54} Q${a.x + 84} ${a.y + 63} ${a.x + 94} ${a.y + 63} H${b.x - 95} Q${b.x - 80} ${a.y + 63} ${b.x - 80} ${a.y + 48} V${b.y - 7} Q${b.x - 80} ${v} ${b.x - 65} ${v} H${u}`;
  return `M${x} ${y} C${(x + u) / 2} ${y} ${(u + x) / 2} ${v} ${u} ${v}`;
}
function detail(n, nodes, edges, r) {
  const i = nodes.indexOf(n);
  let t = n.data,
    a = typeof t === 'string' ? null : arr(t);
  const names = (direction) =>
    edges
      .filter((e) => e[direction] === i)
      .map((e) => nodes[e[1 - direction]].name)
      .join(' + ');
  const end = {
    prior: 'Đối chiếu phân phối',
    z: 'Actor và Critic',
    critic: 'Chỉ hiển thị',
    actor: 'Thực thi',
    encoder: 'Posterior',
  };
  const v = t?.shape
    ? num(t.min) + ' … ' + num(t.max)
    : a
      ? a.length <= 4
        ? a.map((v) => num(v, 4)).join(' · ')
        : num(Math.min(...a)) + ' … ' + num(Math.max(...a))
      : n.id === 'pixels'
        ? num(r.trace.pixel_min) + ' … ' + num(r.trace.pixel_max)
        : n.id === 'rgb'
          ? num(r.raw_info?.low) + ' … ' + num(r.raw_info?.high)
          : '0 … 255';
  return `<h2>${n.name}</h2><p>${esc(n.desc)}</p><div class="equation">${esc(n.eq)}</div>
 ${info('Nhận từ', names(1) || { old: 'RSSM và lệnh trước', h0: 'Bước t − 1', embedding: 'Ảnh + số đo', latent: 'hₜ và zₜ' }[n.id] || 'MetaDrive')}
 ${info('Đầu ra', t?.shape ? 'float32 · ' + t.shape.join(' × ') : esc(n.shape))}
 ${info(a && a.length <= 4 ? 'Giá trị' : 'Khoảng', esc(v))}
 ${info('Chuyển đến', names(0) || end[n.id] || '—')}
 ${n.id === 'old' ? info('aₜ₋₁', pair(r.trace.prev)) : ''}
 ${a ? '<canvas id="heat" height="82" width="400"></canvas><div class="row hint"><span class="heat-key negative">Âm</span><span class="heat-key neutral">0</span><span class="heat-key">Dương</span><button id="array" class="flat">Xem số</button></div>' : `<div class="pixelpeek"><img alt="Khung ảnh đầu vào" class="pixels" src="${img(t)}"><button id="pixel" class="quiet">Xem pixel</button></div>`}`;
}
export function diagram(r) {
  const [nodes, edges] = graph(r);
  const selected =
    nodes.find((n) => n.id === S.block) ||
    nodes.find((n) => n.id === { 2: 'pixels', 3: 'posterior', 5: 'actor' }[S.page]);
  S.block = selected.id;
  return `<div class="diagram layout"><section class="paper board"><div class="row"><h2>${['Thu nhận quan sát', 'Hai nhánh RSSM', '', 'Tạo lệnh và đọc giá trị'][S.page - 2]}</h2><div class="group">
 ${button('out', '', 'zoom-out', 'flat')}${button('in', '', 'zoom-in', 'flat')}${button('slow', 'Phát chậm', 'play', 'quiet')}</div></div>
 <div class="drawing"><svg viewBox="0 0 830 318" role="group" aria-label="Sơ đồ của bước đang chọn" style="min-width:${S.zoom * 100}%">
 <defs><marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L8 4L0 8Z" fill="var(--wire)"/></marker></defs>
 ${edges.map(([i, j, v]) => `<path class="wire" data-to="${j}" d="${edge(nodes[i], nodes[j], v)}" marker-end="url(#arrow)"/>`).join('')}
 ${nodes
   .map(
     (
       n,
     ) => `<g role="button" aria-label="${n.name}" tabindex="0" data-node="${n.id}" transform="translate(${n.x},${n.y})" class="node ${n === selected ? 'selected' : ''}">
 <rect class="highlight" x="-45" y="-59" width="101" height="72" rx="7"/>${tile(n)}
 <text y="32">${n.name}</text><text class="shape" y="51">${n.shape}</text></g>`,
   )
   .join('')}</svg></div>
 <div id="story" class="hint">Chọn khối để xem chi tiết. Ô màu biểu diễn một phần dữ liệu. ${S.v.playing ? 'Tạm dừng để phát chậm.' : ''}</div>
 </section><section class="paper detail" id="details">${detail(selected, nodes, edges, r)}</section></div>`;
}
function pixels(r) {
  popup(
    'Từ ảnh đến tensor',
    `<p>Ảnh mô hình tại t. Chọn một điểm để xem ba kênh theo đúng thứ tự trong bộ nhớ. Thao tác chia 255 không đổi vị trí pixel.</p>
 <div class="fields"><canvas id="samplepixel" width="64" height="64"></canvas>
 <div id="numbers"></div></div>`,
  );
  const canvas = $('#samplepixel'),
    ctx = canvas.getContext('2d', { willReadFrequently: true });
  const pic = new Image();
  function read(x, y) {
    const a = Array.from(ctx.getImageData(x, y, 1, 1).data.slice(0, 3));
    $('#numbers').innerHTML =
      info('Hàng · Cột', y + ' · ' + x) +
      (r.raw_info.center && x === 32 && y === 32
        ? info('Camera gốc', r.raw_info.center.map((x) => num(x, 5)).join(' · '))
        : '') +
      info('HWC · uint8', a.join(' · ')) +
      a.map((v, i) => info(`x[0, ${i}, ${y}, ${x}]`, num(Math.fround(v / 255), 7))).join('') +
      '<p class="hint">Giá trị tính lại từ PNG đầu vào đã lưu. Không chạy lại Encoder.</p>';
  }
  pic.onload = () => {
    ctx.drawImage(pic, 0, 0);
    read(32, 32);
  };
  pic.src = img(r.image);
  canvas.onclick = (e) =>
    read(
      Math.min(63, Math.floor((e.offsetX * 64) / canvas.clientWidth)),
      Math.min(63, Math.floor((e.offsetY * 64) / canvas.clientHeight)),
    );
}
export function enableGraph(r) {
  if (!$('#details')) return;
  const [nodes, edges] = graph(r);
  function select(n) {
    S.block = n.id;
    document
      .querySelectorAll('[data-node]')
      .forEach((el) => el.classList.toggle('selected', el.dataset.node === n.id));
    $('#details').innerHTML = detail(n, nodes, edges, r);
    if ($('#pixel')) $('#pixel').onclick = () => pixels(r);
    let canvas = $('#heat');
    if (!canvas) return;
    const a = arr(n.data),
      ctx = canvas.getContext('2d'),
      max = Math.max(1e-8, ...a.map(Math.abs));
    const cols = a.length === 1024 ? 32 : Math.min(64, a.length);
    const w = canvas.width / cols,
      h = canvas.height / Math.ceil(a.length / cols);
    const palette = getComputedStyle(canvas);
    const negative = palette.getPropertyValue('--negative').trim();
    const positive = palette.getPropertyValue('--positive').trim();
    const neutral = palette.getPropertyValue('--neutral').trim();
    a.forEach((v, i) => {
      ctx.fillStyle = v === 0 ? neutral : v < 0 ? negative : positive;
      ctx.globalAlpha = 0.09 + (0.91 * Math.abs(v)) / max;
      ctx.fillRect((i % cols) * w, Math.floor(i / cols) * h, Math.max(1, w - 1), Math.max(1, h - 0.6));
    });
    $('#array').onclick = () =>
      popup(
        n.name,
        `<p>Chỉ số sau khi trải phẳng · ${a.length} phần tử</p><div class="numbers">${Array.from(a, (v, i) => `<span><small>${i}</small> ${num(v, 6)}</span>`).join('')}</div>`,
      );
  }
  select(nodes.find((n) => n.id === S.block) || nodes[0]);
  document.querySelectorAll('[data-node]').forEach((el) => {
    el.onclick = () => select(nodes.find((n) => n.id === el.dataset.node));
    el.onkeydown = (e) => {
      if (e.key === 'Enter' || e.key === ' ') el.onclick();
    };
  });
  for (const [id, d] of [
    ['in', 0.25],
    ['out', -0.25],
  ]) {
    const el = $('#' + id);
    el.title = d > 0 ? 'Phóng to' : 'Thu nhỏ';
    el.onclick = () => {
      S.zoom = Math.max(1, Math.min(2, S.zoom + d));
      $('.drawing svg').style.minWidth = S.zoom * 100 + '%';
    };
  }
  const board = $('.board'),
    btn = $('#slow');
  btn.disabled = S.v.playing;
  if (btn.disabled) btn.title = 'Tạm dừng phiên để trình diễn một bước.';
  btn.onclick = async () => {
    btn.disabled = true;
    $('#story').textContent =
      'Phát chậm dữ liệu của một bước đã ghi. Thời lượng minh họa độc lập với thời gian tính.';
    const order =
      S.page === 3 ? [0, 2, 1, 3, 4, 5, 6, 7] : S.page === 5 ? [0, 1, 2, 4, 6, 7, 3, 5] : [0, 1, 2, 3, 4, 5];
    for (const i of order) {
      if (!board.isConnected) return;
      select(nodes[i]);
      board.querySelectorAll('.particle').forEach((c) => c.remove());
      board.querySelectorAll('.wire').forEach((el) => {
        const dest = +el.dataset.to === i;
        el.classList.toggle('moving', dest);
        if (!dest || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
        const svgNS = 'http://www.w3.org/2000/svg';
        const flight = document.createElementNS(svgNS, 'g');
        flight.classList.add('particle');
        const motion = document.createElementNS(svgNS, 'animateMotion');
        motion.setAttribute('path', el.getAttribute('d'));
        motion.setAttribute('dur', '0.92s');
        motion.setAttribute('begin', 'indefinite');
        motion.setAttribute('fill', 'freeze');
        if (S.page === 2 && ['bytes', 'pixels'].includes(nodes[i].id)) {
          const pic = document.createElementNS(svgNS, 'image');
          pic.setAttribute('href', img(r.image));
          for (const [k, v] of Object.entries({ x: -12, y: -12, width: 24, height: 24 }))
            pic.setAttribute(k, v);
          flight.append(pic);
        } else {
          const dot = document.createElementNS(svgNS, 'rect');
          for (const [k, v] of Object.entries({
            x: -5,
            y: -5,
            width: 10,
            height: 10,
            rx: 2,
            fill: 'var(--primary)',
          }))
            dot.setAttribute(k, v);
          flight.append(dot);
        }
        flight.append(motion);
        el.parentNode.append(flight);
        motion.beginElement();
      });
      await new Promise((f) => setTimeout(f, 1150));
    }
    if (board.isConnected) {
      board.querySelectorAll('.particle').forEach((c) => c.remove());
      board.querySelectorAll('.moving').forEach((e) => e.classList.remove('moving'));
      $('#story').textContent = 'Đã xem hết các khối của bước ' + r.t + '. Xe vẫn đang tạm dừng.';
      btn.disabled = false;
    }
  };
}
