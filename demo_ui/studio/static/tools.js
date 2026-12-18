import {
  S,
  $,
  ico,
  button,
  options,
  api,
  img,
  num,
  esc,
  info,
  pct,
  pair,
  spark,
  message,
  popup,
  values,
  stepLabel,
} from './common.js';

export function clearTools() {
  S.input = S.baseline = S.result = null;
}
const picker = (id, arr, v) => `<select id="${id}">${options(arr, v)}</select>`;
function sandbox() {
  const a = S.input,
    b = S.baseline,
    r = S.result;
  return `<div class="layout sandbox"><section class="paper">
 <div class="row"><h2>Nguồn đầu vào</h2>${button('sampleLive', 'Lấy bước hiện tại', 'camera', 'quiet')}</div>
 <div class="sampleRow">${picker('sample', S.cat.samples, S.sample)}${button('readSample', 'Lấy mẫu', '', 'quiet')}</div>
 ${
   a
     ? `<div class="sampleRow"><img alt="Ảnh thử nghiệm" src="${img(a.image)}"><div><b>${a.history === 'live' ? 'Giữ lịch sử tại t = ' + a.t : 'Khởi tạo RSSM từ đầu'}</b>
 <p class="hint">${a.history === 'live' ? 'Dùng đúng h, z và lệnh trước của phiên đang dừng.' : 'h = 0, lớp 0 ở mỗi nhóm z, lệnh trước [0, 0].'} Thử riêng, không tác động đến xe.</p>
 <label class="link">Thay ảnh RGB 64 × 64<input type="file" id="upload" accept=".png,.jpg,.jpeg" hidden></label></div></div>
 <div class="row"><h3>Vector c23</h3>${button('editJSON', 'Nhập dãy số', 'pen-line', 'flat')}</div>
 <div class="editgrid">${a.state.map((v, i) => `<label title="${esc(S.cat.sensors[i])}">c[${i}]<input type="number" step="any" required min="${i === 20 || i === 21 ? -1 : 0}" max="1" value="${v == null ? '' : +v}" data-dim="${i}"></label>`).join('')}</div>
 <p class="hint" id="sensorHint">Chọn một ô để xem ý nghĩa. c[20] và c[21] từ −1 đến 1, các ô khác từ 0 đến 1.</p>`
     : '<p>Lấy ảnh và 23 số đo từ thư mục demo_samples hoặc từ một bước đang tạm dừng.</p>'
 }
 </section>
 <section class="paper labout"><h2>So sánh suy luận</h2>
 ${S.v.model ? `<div class="hint">Checkpoint ${esc(S.v.model.sha.slice(0, 10))} · Chỉ tính đến lệnh Actor</div>` : '<p>Chọn <a href="#p1">Thiết lập → Xác thực</a> để nạp mô hình c23.</p>'}
 ${
   b
     ? `<table><thead><tr><th>Đầu ra</th><th>Ban đầu</th><th>Sau sửa</th></tr></thead><tbody>
 ${[
   ['Lái · mạng', 'net', 0],
   ['Ga · mạng', 'net', 1],
   ['Lái · Actor', 'actor', 0],
   ['Ga · Actor', 'actor', 1],
   ['Giá trị Critic', 'critic'],
 ]
   .map(
     ([label, key, i]) =>
       `<tr><td>${label}</td><td>${num(i == null ? b[key] : b[key][i], 5)}</td><td>${num(i == null ? r?.[key] : r?.[key][i], 5)}</td></tr>`,
   )
   .join('')}
 </tbody></table>
 ${
   r
     ? `<h3>Độ lệch lớn nhất |Δ|</h3>${['embedding', 'h', 'posterior', 'z', 'features']
         .map((k) => {
           const x = values(b.tensors[k]),
             y = values(r.tensors[k]);
           return info(k, num(Math.max(...x.map((v, i) => Math.abs(v - y[i]))), 6));
         })
         .join('')}`
     : '<p>Thay đổi ảnh hoặc một số đo rồi suy luận lại để thấy chênh lệch.</p>'
 }`
     : '<div class="emptyLab">' + ico('flask-conical', 40) + '<p>Chưa có kết quả thử.</p></div>'
 }
 <div class="actions">${button('undo', 'Khôi phục', 'rotate-ccw')}${button('infer', 'Chạy suy luận', 'play', 'primary')}</div>
 </section></div>`;
}
function recordings() {
  const v = S.v,
    r = v.mode === 'replay' ? v.snap : null;
  return `<div class="layout recordings"><section class="paper">
 <div class="row"><h2>Hành trình trên máy</h2>${button('refreshRuns', '', 'refresh-cw', 'flat')}</div>
 <p class="hint">Đọc từng bước trên CPU, không cần nạp mô hình. Chọn bản ghi để xem lại ở các trang phân tích.</p>
 <div class="library">${S.cat.runs.map((n) => `<button data-run="${esc(n)}" class="${v.init?.folder === n ? 'quiet' : ''}">${ico('clapperboard')}<span>${esc(n)}</span>${ico('chevron-right')}</button>`).join('') || '<p>Chưa có hành trình. Bật Lưu hành trình ở trang Thiết lập trước khi chạy.</p>'}</div>
 <label class="btn wide">${ico('upload')} Nhập bản ghi ZIP<input id="import" type="file" accept=".zip" hidden></label>
 </section><section class="paper replayShot">${
   r
     ? `<div class="row"><h2>Seed ${esc(v.init.cfg.seed)} · ${v.count} bước</h2><a class="btn" download="hanh-trinh.zip" href="/export?name=${encodeURIComponent(v.init.folder)}">${ico('download')} Xuất ZIP</a></div>
 <img id="replayPhoto" src="${img(r.scene || r.top || r.image)}" alt="Khung hình đã lưu">
 <div class="row"><b id="seekLabel">${stepLabel()}</b>
 ${v.init.first_change != null ? button('firstChange', 'Can thiệp đầu · t = ' + v.init.first_change, 'shield-check', 'quiet') : ''}
 <a href="#p2">Xem mô phỏng</a></div>
 <input aria-label="Chọn bước" type="range" min="0" max="${v.count - 1}" id="seek" value="${v.index}">
 <p class="hint">${r.trace ? 'Có dữ liệu trung gian. Chuyển qua các bước 03–07 để xem cùng thời điểm.' : 'Bản ghi cũ. Chỉ hiển thị dữ liệu có sẵn.'}</p>`
     : `<div class="blank"><img src="route.svg" alt=""><h2>Phát lại trên CPU</h2><p>${v.mode === 'live' ? 'Dừng mô phỏng trước khi mở bản ghi.' : 'Chọn hành trình bên trái để bắt đầu.'}</p></div>`
 }</section></div>`;
}
function stats() {
  const ev = S.cat.evaluations;
  // Pick a complete pair from one experiment. Older installations keep their defaults.
  const [left, right] = [
    ['c23_73100_pure.json', 'ppo_73100_pure.json'],
    ['c23_10000_pure.json', 'c23_10000_shield.json'],
  ].find((pair) => pair.every((name) => ev.includes(name))) ||
    ['baseline_c23_pure.json', 'baseline_ppo_pure.json'];
  return `<section class="paper stats">
 <div class="row"><h2>Kết quả đánh giá đã lưu</h2><span>evaluation/results</span></div>
 <div class="fields">${picker('left', ev, S.left || left)}${picker('right', ev, S.right || right)}</div>
 <div id="results">Đang đọc các chuyến…</div>
 <details><summary>Đường huấn luyện từ nhật ký JSONL</summary><div class="sampleRow">
 ${picker('log', S.cat.logs)}<label class="btn">Mở tệp<input id="logFile" type="file" accept=".jsonl" hidden></label></div>
 <div id="chart">${S.cat.logs.length ? 'Chọn nhật ký.' : 'Chưa có nhật ký trong logs. Có thể mở tệp JSONL từ máy.'}</div></details></section>`;
}
const guideText = [
  [
    'Chọn kịch bản',
    'Chọn checkpoint c23 đáng tin cậy và thiết bị. Xác thực để nạp mô hình. Khởi tạo để xem bản đồ ở t = 0. Bật Lưu hành trình nếu cần xem lại.',
  ],
  [
    'Quan sát xe',
    'Bắt đầu rồi tạm dừng. Dùng phím dấu chấm để tiến một bước. Khung chính cho thấy kết quả sau lệnh. Tốc độ phát là mục tiêu, phụ thuộc thời gian render.',
  ],
  [
    'Đọc dữ liệu',
    'So sánh ảnh mô hình tại t và t + 1. Ảnh đầu vào giữ thứ tự kênh mà mã gốc đưa vào Encoder. Camera theo xe dùng một bộ đệm riêng.',
  ],
  [
    'Xem bộ nhớ',
    'Chọn từng khối, mở giá trị hoặc phát chậm luồng dữ liệu đã ghi. Prior và posterior cùng dùng h. Decoder và các đầu dự báo không tham gia chọn lệnh.',
  ],
  [
    'Kiểm tra c23',
    'Chọn một trong 23 chiều để đối chiếu số đo, thống kê checkpoint và giá trị đưa vào Actor.',
  ],
  [
    'Phân tích quyết định',
    'Xem đầu ra mạng trước và sau các quy tắc. Critic được tính riêng để tham khảo. Giá trị này không được đưa ngược về Actor lúc chạy.',
  ],
  [
    'Kiểm tra can thiệp',
    'So sánh lệnh Actor và lệnh chuyển đến xe. Lớp hỗ trợ dùng thông tin từ mô phỏng và không đảm bảo tránh mọi sự cố.',
  ],
  [
    'Thử đầu vào',
    'Lấy bước đang dừng hoặc chọn mẫu và khởi tạo lịch sử rõ ràng. Thử đổi một giá trị và chạy lại trên bản sao trạng thái.',
  ],
  [
    'Phát lại',
    'Nhập ZIP hoặc chọn hành trình cục bộ. Kéo thanh bước và chuyển trang để xem đúng thời điểm. Phát lại không tính lại chính sách.',
  ],
  [
    'Đối chứng',
    'Đọc số liệu theo cùng thứ tự mã và giới hạn bước. Kiểm tra cả hai chế độ khiên. Tách các lần chạy lưu sẵn khỏi chuyến đang trình diễn.',
  ],
];
export function tools() {
  if (S.page === 7) return sandbox();
  if (S.page === 8) return recordings();
  if (S.page === 9) return stats();
  return `<section class="paper guide"><div class="row"><h2>Trình diễn theo từng bước</h2><span>← → Chuyển trang &nbsp; · &nbsp; Space Phát / Dừng &nbsp; · &nbsp; . Một bước</span></div>
 <div class="guidegrid">${guideText.map(([title, txt], i) => `<a href="#p${i + 1}"><b>${String(i + 1).padStart(2, '0')} &nbsp; ${title}</b><p>${txt}</p></a>`).join('')}</div>
 <p class="hint">Nếu máy thiếu CUDA, chọn CPU. Nếu thiếu MetaDrive, mở Phát lại. Lệnh Dừng giải phóng cả trình mô phỏng và mô hình.</p></section>`;
}
function showLog(rows) {
  if (!Array.isArray(rows) || !rows.length || rows.length > 20000) throw Error('Cần 1 đến 20.000 dòng JSON.');
  let keys = Array.from(new Set(rows.flatMap((r) => Object.keys(r).filter((k) => Number.isFinite(r[k])))));
  if (keys.length < 2) throw Error('Cần hai cột số.');
  $('#chart').innerHTML = `<div class="fields">${picker(
    'axis',
    keys,
    keys.find((k) => ['step', 'update', 'env_steps'].includes(k)),
  )}${picker(
    'loss',
    keys,
    keys.find((k) => k === 'train_mean' || k.includes('loss')) ||
      keys.find((k) => !['step', 'update', 'env_steps'].includes(k)),
  )}</div><div id="trend"></div>`;
  function update() {
    const x = $('#axis').value,
      y = $('#loss').value;
    const data = rows.filter((r) => Number.isFinite(r[x]) && Number.isFinite(r[y]));
    if (!data.length) {
      $('#trend').textContent = 'Hai cột không có giá trị chung.';
      return;
    }
    // Two aligned series only for pre-aggregated validation intervals.
    const paired = ['step', 'update'].includes(x) && y === 'train_mean' &&
      data.every((r) => Number.isFinite(r.validation));
    const xs = data.map((r) => r[x]),
      ys = paired ? data.flatMap((r) => [r[y], r.validation]) : data.map((r) => r[y]);
    const x0 = Math.min(...xs),
      x1 = Math.max(...xs),
      lo = Math.min(...ys),
      hi = Math.max(...ys);
    const xx = (v) => (x0 === x1 ? 470 : 84 + (772 * (v - x0)) / (x1 - x0));
    const yy = (v) => (lo === hi ? 84 : 148 - (128 * (v - lo)) / (hi - lo));
    const tick = (v) =>
      v.toLocaleString('vi-VN', {
        maximumSignificantDigits: 5,
        notation: Math.abs(v) > 1e6 || (v && Math.abs(v) < 0.0001) ? 'scientific' : 'standard',
      });
    const ticks = (a, b) => (a === b ? [a] : [a, a + (b - a) / 2, b]);
    $('#trend').innerHTML =
      `<svg viewBox="0 0 900 181" role="img" aria-label="${esc(y)} theo ${esc(x)}" style="width:100%; font-size:12px;fill:var(--muted);cursor:crosshair">
      ${ticks(lo, hi)
        .map(
          (v) =>
            `<path d="M84 ${yy(v)}H856" stroke="var(--line)"/><text x="76" y="${yy(v) + 4}" text-anchor="end">${tick(v)}</text>`,
        )
        .join('')}
      ${ticks(x0, x1)
        .map((v) => `<text x="${xx(v)}" y="172" text-anchor="middle">${tick(v)}</text>`)
        .join('')}
      <polyline fill="none" stroke="var(--positive)" stroke-width="1.7" points="${data.map((r) => [xx(r[x]), yy(r[y])]).join(' ')}"/>
      ${paired ? `<polyline fill="none" stroke="var(--negative)" stroke-width="2" stroke-dasharray="6 3" points="${data.map((r) => [xx(r[x]), yy(r.validation)]).join(' ')}"/>` : ''}
      <circle r="4" fill="var(--intervention)" stroke="#fff" stroke-width="1.5"/></svg>
      <div class="row"><span>${paired ? '<span style="color:var(--positive)">━ Học · TB theo khoảng</span> &nbsp; <span style="color:var(--negative)">┄ Xác thực</span>' : data.length + ' bản ghi · Chỉ vào đường để đọc giá trị'}</span><b></b></div>`;
    const plot = $('#trend svg'),
      dot = plot.querySelector('circle'),
      text = $('#trend b');
    function pick(row) {
      dot.setAttribute('cx', xx(row[x]));
      dot.setAttribute('cy', yy(row[y]));
      text.textContent = paired
        ? `Mốc ${tick(row[x])} · Học ${tick(row[y])} · Xác thực ${tick(row.validation)}`
        : x + ' = ' + tick(row[x]) + '   ·   ' + y + ' = ' + tick(row[y]);
    }
    pick(data[data.length - 1]);
    plot.onpointermove = (e) => {
      const pos = new DOMPoint(e.clientX, e.clientY).matrixTransform(plot.getScreenCTM().inverse());
      let best = Infinity,
        selected = data[0];
      for (const r of data) {
        const d = (pos.x - xx(r[x])) ** 2 + (paired ? 0 : (pos.y - yy(r[y])) ** 2);
        if (d < best) {
          best = d;
          selected = r;
        }
      }
      pick(selected);
    };
  }
  $('#loss').onchange = $('#axis').onchange = update;
  update();
}
// A different selection (or a page change) invalidates the previous read.
// Keep the chart and comparison independent, including reads from local files.
const pendingReads = new WeakMap();
async function displayLatest(target, read, render) {
  const id = Symbol();
  pendingReads.set(target, id);
  const current = () => target.isConnected && pendingReads.get(target) === id;
  target.textContent = 'Đang đọc dữ liệu…';
  try {
    const data = await read();
    if (current()) render(data);
  } catch (error) {
    if (current()) target.textContent = 'Không thể hiển thị dữ liệu. ' + error.message;
  }
}
function compare() {
  const el = $('#results');
  S.left = $('#left').value;
  S.right = $('#right').value;
  return displayLatest(
    el,
    () => Promise.all([S.left, S.right].map((n) => api('/evaluation?name=' + encodeURIComponent(n)))),
    (list) => showComparison(el, list),
  );
}
function showComparison(el, list) {
  const [a, b] = list,
    paired =
      a.horizon != null &&
      b.horizon === a.horizon &&
      a.seeds.every((x) => x != null) &&
      JSON.stringify(a.seeds) === JSON.stringify(b.seeds);
  const bar = (x, i) =>
    `<div class="evalBar"><i style="width:${Math.max(0, Math.min(100, x * 100))}%;background:${i ? '#9078b2' : 'var(--positive)'}"></i></div>${pct(x, 2)}`;
  el.innerHTML = `<table><thead><tr><th>Chỉ số</th>${list.map((d) => `<th>${esc(d.source.replace('.json', ''))}</th>`).join('')}</tr></thead>
 <tbody>${['finish', 'route', 'crash', 'out'].map((key, i) => `<tr><td>${['Về đích', 'Hoàn thành tuyến', 'Sự cố tổng hợp', 'Ra khỏi đường'][i]}</td>${list.map((x, j) => `<td>${bar(x.summary[key], j)}</td>`).join('')}</tr>`).join('')}</tbody></table>
 <p class="hint">${paired ? 'Trùng ' + a.seeds.length + ' mã và giới hạn ' + a.horizon + ' bước.' : 'Khác hoặc thiếu mã / giới hạn bước. Không so sánh ghép cặp.'} Kết quả lưu sẵn. Cần kiểm tra phiên bản, trọng số và điều kiện của từng lần chạy.</p>
 <div class="groups">${list.map((x) => `<div><h3>${esc(x.source.split('.')[0])} · ${Math.round(x.summary.finish * x.summary.episodes)}/${x.summary.episodes}</h3><div class="seedlist">${x.episodes.map((e) => `<span class="${e.success ? 'pass' : 'fail'}" title="Tiến độ ${pct(e.route_completion)}">${esc(e.seed)} ${e.success ? '✓' : '×'}</span>`).join('')}</div></div>`).join('')}</div>`;
}
export function wireTools({ cmd, go, refresh }) {
  const redraw = () => {
    $('#stage').innerHTML = tools();
    wireTools({ cmd, go, refresh });
  };
  if (S.page === 7) {
    $('#sampleLive').disabled = S.v.mode !== 'live' || !S.v.snap || S.v.playing;
    $('#sampleLive').onclick = () => {
      const r = S.v.snap;
      S.original = { image: r.image, state: r.state.slice(), history: 'live', episode: r.episode, t: r.t };
      S.input = structuredClone(S.original);
      S.baseline = r.trace;
      S.result = null;
      redraw();
    };
    $('#readSample').onclick = async () => {
      S.sample = $('#sample').value;
      S.original = { ...(await api('/sample?name=' + encodeURIComponent(S.sample))), history: 'initial' };
      S.input = structuredClone(S.original);
      S.baseline = S.result = null;
      redraw();
    };
    $('#infer').disabled = !S.input || !S.v.model || S.v.playing;
    $('#undo').disabled = !S.input;
    $('#undo').onclick = () => {
      S.input = structuredClone(S.original);
      S.result = null;
      redraw();
    };
    $('#infer').onclick = async () => {
      const x = structuredClone(S.input);
      if (!x.state.every((v, i) => Number.isFinite(v) && v <= 1 && v >= (i == 20 || i == 21 ? -1 : 0)))
        throw Error('Kiểm tra miền của 23 số đo. Chỉ c[20] và c[21] được âm.');
      if (!S.baseline) S.baseline = await cmd('experiment', S.original, 'Suy luận mẫu gốc');
      S.result = await cmd('experiment', x, 'Suy luận đầu vào mới');
      redraw();
    };
    if (!S.input) return;
    const undoButton = $('#undo'),
      runButton = $('#infer');
    document.querySelectorAll('[data-dim]').forEach((el) => {
      el.oninput = () => {
        S.input.state[+el.dataset.dim] = el.valueAsNumber;
        if (S.result) {
          S.result = null;
          const out = $('.labout');
          out.innerHTML = '<h2>Đầu vào đã đổi</h2><p>Chạy lại để cập nhật kết quả.</p>';
          const row = document.createElement('div');
          row.className = 'actions';
          row.append(undoButton, runButton);
          out.append(row);
        }
      };
      el.onfocus = () => ($('#sensorHint').textContent = S.cat.sensors[+el.dataset.dim]);
    });
    $('#editJSON').onclick = () => {
      popup(
        'Nhập 23 số theo thứ tự c23',
        `<textarea rows="6" id="raw">${esc(JSON.stringify(S.input.state))}</textarea>${button('use', 'Áp dụng', 'check', 'primary')}`,
      );
      $('#use').onclick = () => {
        try {
          const a = JSON.parse($('#raw').value);
          if (
            !Array.isArray(a) ||
            a.length !== 23 ||
            !a.every((v, i) => Number.isFinite(v) && v <= 1 && v >= (i == 20 || i == 21 ? -1 : 0))
          )
            throw Error();
          S.input.state = a;
          S.result = null;
          $('#inspect').close();
          redraw();
        } catch {
          $('#raw').setCustomValidity('Cần 23 số từ 0 đến 1, riêng c[20] và c[21] từ −1 đến 1.');
          $('#raw').reportValidity();
          $('#raw').oninput = () => $('#raw').setCustomValidity('');
        }
      };
    };
    $('#upload').onchange = (e) => {
      const file = e.target.files[0];
      if (!file) return;
      if (file.size > 160000 || !['image/png', 'image/jpeg'].includes(file.type)) {
        message('Chọn PNG hoặc JPEG RGB 64 × 64 dưới 160 KB.', true);
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        S.input.image = reader.result;
        S.result = null;
        redraw();
      };
      reader.readAsDataURL(file);
    };
  } else if (S.page === 8) {
    document
      .querySelectorAll('[data-run]')
      .forEach((e) => (e.onclick = () => cmd('replay', { name: e.dataset.run })));
    $('#refreshRuns').onclick = async () => {
      await refresh();
      redraw();
    };
    $('#import').onchange = async (e) => {
      if (!e.target.files[0]) return;
      const result = await api('/import', e.target.files[0]);
      await refresh();
      if (S.page === 8 && S.v.mode === 'idle') await cmd('replay', result);
      else {
        if (S.page === 8) redraw();
        message('Đã nhập ' + result.name + '. Chọn trong Phát lại để mở.');
      }
    };
    if ($('#seek')) $('#seek').onchange = (e) => cmd('seek', { index: +e.target.value });
    if ($('#firstChange'))
      $('#firstChange').onclick = async () => {
        await cmd('seek', { index: S.v.init.first_change });
        go(6);
      };
  } else if (S.page === 9) {
    $('#left').onchange = $('#right').onchange = compare;
    compare();
    const log = $('#log');
    const chart = $('#chart');
    $('#logFile').onchange = (e) => {
      const file = e.target.files[0];
      if (!file) return;
      e.target.value = '';
      log.querySelector('[data-local]')?.remove();
      const local = new Option('Tệp trên máy · ' + file.name, '', false, true);
      local.dataset.local = '';
      local.disabled = true;
      log.add(local);
      displayLatest(chart, async () => {
        if (file.size > 20000000) throw Error('Chọn nhật ký dưới 20 MB.');
        return (await file.text())
          .trim()
          .split(/\r?\n/)
          .map((x) => JSON.parse(x));
      }, showLog);
    };
    log.onchange = () => {
      log.querySelector('[data-local]')?.remove();
      const name = log.value;
      return displayLatest(chart, async () => (await api('/log?name=' + encodeURIComponent(name)))[0], showLog);
    };
    if (S.cat.logs.length) log.onchange();
  }
}
