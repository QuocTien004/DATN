import {
  S,
  $,
  ico,
  button,
  values,
  num,
  img,
  pair,
  model,
  info,
  esc,
  popup,
  line,
  pct,
  spark,
  stepLabel,
  source,
} from './common.js';
import { diagram, enableGraph } from './graph.js';

const reasons = {
  turn: 'Giới hạn ga khi vào cua',
  junction: 'Hạn chế ga tại vùng giao nhau',
  lead_stop: 'Phanh gấp khi bám gần',
  follow: 'Giảm tốc theo xe cùng hướng',
  cross_stop: 'Phanh gấp với vật cản khác hướng',
  cross: 'Giảm tốc theo vật cản khác hướng',
  floor: 'Bù ga để khởi hành',
  restart: 'Thoát trạng thái đứng yên',
  creep: 'Nhích qua vật cản',
  bypass: 'Chuyển hướng tránh kẹt',
};
function blank(title, txt, canStep) {
  return `<section class="paper blank"><img src="route.svg" alt=""><h2>${title}</h2><p>${txt}</p>
 <div class="group">${canStep ? button('one', 'Chạy một bước', 'step-forward', 'primary') : '<a class="btn primary" href="#p1">Thiết lập</a>'}<a class="btn" href="#p9">Mở bản ghi</a></div></section>`;
}
function live(r) {
  const { init, mode, history } = S.v,
    cfg = init.cfg,
    f = r?.flags || {};
  const scene = r?.scene || init.scene || r?.top || r?.image;
  const action = r?.action_executed;
  const crash = f.crash || f.crash_vehicle || f.crash_object || f.crash_sidewalk;
  const status = f.arrive_dest
    ? 'Về đích'
    : crash
      ? 'Va chạm'
      : f.out_of_road
        ? 'Ra khỏi đường'
        : r?.truncated
          ? 'Hết thời gian'
          : r
            ? 'Đang trên tuyến'
            : 'Chờ lệnh đầu';
  const route = r?.route_completion;
  return `<div class="layout driving"><section class="paper cinema">
 <div class="row"><h2>${ico('camera')} ${r?.scene || init.scene ? 'Camera theo xe' : r?.top ? 'Góc nhìn từ trên' : 'Ảnh mô hình'}</h2><span>${r?.scene || init.scene ? 'Khung hình t + 1'.replace('t + 1', r ? 't + 1' : 'ban đầu') : 'Bản ghi cũ'}</span></div>
 <div class="film"><img id="scene" alt="Cảnh MetaDrive" src="${img(scene)}">
 <div class="osd">${ico('route', 16)} ${esc(cfg.seed)} <i></i> ${stepLabel()}</div>
 <button id="big" title="Phóng to khung hình">${ico('maximize')}</button></div>
 <div class="row progressTitle"><b>Tiến độ tuyến</b><strong>${pct(route)}</strong></div>
 <progress max="1" value="${route == null ? 0 : +route}"></progress>
 <div class="row hint"><span>Mật độ ${num(cfg.density ?? cfg.traffic_density, 2)} &nbsp; · &nbsp; Tai nạn ${num(cfg.accident ?? cfg.accident_prob, 2)}</span><span>Giới hạn ${esc(cfg.horizon)} bước</span></div>
 </section>
 <section class="paper telemetry">
 <div class="row"><h2>${ico('gauge')} Tốc độ</h2><span class="textstate ${crash || f.out_of_road ? 'incident' : !r || r.truncated ? 'idle' : ''}">${status}</span></div>
 <div class="speed">${num(r?.speed, 1)} <small>km/h</small></div>
 <hr><h3>Lệnh thực thi tại t</h3>
 ${action ? line('Lái', action[0]) + line('Ga/phanh', action[1]) : '<p>Chưa thực thi hành động.</p>'}
 ${info('Safety Shield', !cfg.shield ? 'Đã tắt' : !r ? 'Đã bật' : r.changed || r.shield?.throttle_override || r.shield?.steering_override ? '<span class="warn">Đã can thiệp</span>' : 'Giữ lệnh')}
 <hr>${info('Thưởng bước', num(r?.reward))}${info('Tổng thưởng', num(r?.episode_return, 2))}
 ${info('Va chạm', r ? (crash ? 'Có' : 'Không') : '—')}
 <div class="history"><div class="hint">Ga/phanh · ${history.length} lệnh gần nhất</div>${spark(history.map((a) => a[1]))}</div>
 <button class="wide quiet" id="about">${ico('activity')} Thông tin phiên</button>
 </section></div>`;
}
function strip(r) {
  const t = r.trace;
  if (S.page === 2)
    return `<section class="paper strip"><div class="stripImg"><img alt="Ảnh t" src="${img(r.image)}"><div><b>Ảnh t</b><small>Ảnh mô hình</small></div></div>
 <div><small>Dữ liệu gốc</small>${esc(r.raw_info.dtype)} · ${r.raw_info.shape.join(' × ')}</div>
 <div><small>Tensor đã chuẩn hóa</small>float32 · ${t.pixel_shape.join(' × ')}</div>
 <button class="flat" id="cnn">CNN · ${t.cnn.join(' × ')} ${ico('layers')}</button>
 <div class="stripImg"><img alt="Ảnh t + 1" src="${img(r.next_image)}"><div><b>Ảnh t + 1</b><small>Sau thực thi</small></div></div></section>`;
  if (S.page === 3)
    return `<section class="paper strip">
 <div><small>Đầu vào hồi quy</small>aₜ₋₁ = ${pair(t.prev)}</div>
 <div><small>Nhóm phân loại</small>${model().g} nhóm × ${model().classes} lớp</div>
 <div><small>Trạng thái cho Actor</small>hₜ ∥ vec(zₜ) · ${model().h + model().classes * model().g} số</div>
 <button id="prior" class="quiet">${ico('chart-line')} Prior và posterior</button></section>`;
  return `<section class="paper strip"><div><small>Trước quy tắc (lái / ga)</small>${pair(t.net)}</div>
 <div><small>Sau quy tắc c23</small>${pair(t.actor)}</div><div><small>Critic · chỉ phân tích</small>V = ${num(t.critic, 4)}</div>
 <button id="rules" class="quiet">${ico('sliders-horizontal')} Quy tắc c23</button></section>`;
}
function bridge(r) {
  const t = r.trace,
    m = model(),
    maxMagnitude = Math.max(1e-8, ...t.ctrl.map(Math.abs)),
    idx = S.sensor ?? 19;
  return `<div class="layout bridge"><section class="paper sensorList">
 <div class="row"><h2>Vector điều khiển</h2><span>23 số đo · float32</span></div>
 <div class="sensorGrid">${r.state.map((v, i) => `<button data-sensor="${i}" aria-pressed="${idx === i}"><small>c[${i}]</small><span>${esc(S.cat.sensors[i].split(' / ')[0].replace('Waypoint', 'Điểm').split(' (')[0])}</span><b>${num(v, 4)}</b></button>`).join('')}</div>
 <div class="row hint"><span>0–8 · Xe</span><span>9–18 · Dẫn đường</span><span>19–22 · Lân cận</span></div>
 </section><section class="paper sensorDetail"><div class="row"><h2>c[${idx}]</h2><span>${idx < 19 ? 'MetaDrive' : 'Wrapper · Lidar'}</span></div>
 <p>${esc(S.cat.sensors[idx])}</p>
 <small>${
   [
     'Hai mép đường chia cho bề rộng chuẩn.',
     'Hai mép đường chia cho bề rộng chuẩn.',
     'Hướng tương đối theo làn tham chiếu.',
     'Tốc độ tính bằng km/h trước khi đổi thang.',
     'Lệnh lái theo biên của xe.',
     'Lệnh lái trước trên thang [0, 1].',
     'Lệnh ga/phanh trước trên thang [0, 1].',
     'Góc đổi hướng chia 0,1 rồi chặn về [0, 1].',
     'Độ lệch ngang theo bề rộng làn.',
   ][idx] ||
   (idx < 19
     ? 'Dẫn đường · Điểm ' + (idx < 14 ? '1' : '2') + ' · đã chuẩn hóa'
     : [
         'Tối đa 50 m. Giá trị 1 cũng là mặc định nếu không thấy xe trước.',
         'Chênh lệch dọc, giới hạn ±20 m/s trước khi chia thang.',
         'Độ lệch theo hệ trục xe, giới hạn ±3,5 m.',
         'Điểm nguy cơ trong [0, 1]. Không phải xác suất va chạm.',
       ][idx - 19])
 }</small>
 <div class="equation">c̃ = (c − μ) / σ</div>
 ${info('Giá trị gốc', num(r.state[idx], 6))}${info('Trung bình μ', num(m.mean[idx], 6))}${info('Độ lệch chuẩn σ', num(m.std[idx], 6))}
 ${info('Sau chuẩn hóa', num((r.state[idx] - m.mean[idx]) / m.std[idx], 5))}
 ${info('Vào Actor', num(t.ctrl[idx], 5))}
 <p class="hint">${idx >= 19 ? 'Actor chặn riêng c[19…22] trong [−2,5; 2,5].' : 'Không chặn sau chuẩn hóa ở chiều này.'} Encoder nhận giá trị gốc.</p>
 <div class="vector" role="img" aria-label="Giá trị vào Actor, số dương hướng lên và số âm hướng xuống">${t.ctrl.map((x, i) => `<i title="c[${i}] · ${num(x)}" class="${i === idx ? 'sel' : ''} ${x === 0 ? 'neutral' : x < 0 ? 'negative' : 'positive'}" style="--len:${(Math.abs(x) / maxMagnitude) * 50}%"></i>`).join('')}</div>
 <button class="wide quiet" id="features">Xem đầu vào Actor · ${values(t.tensors.features).length} số</button></section></div>`;
}
function safety(r) {
  const d = r.detail || {},
    cfg = S.v.init.cfg,
    enabled = cfg.shield,
    events = d.events || [];
  const a = r.action_actor,
    b = r.action_executed;
  const card = (title, v) =>
    `<div><h3>${title}</h3>${v ? line('Lái', v[0]) + line('Ga/phanh', v[1]) : 'Thiếu dữ liệu'}</div>`;
  return `<div class="shieldlayout"><section class="paper compare">${card('Lệnh Actor', a)}<div class="arrow">${ico('arrow-right', 23)}</div>
 <div class="shieldIcon${r.changed ? ' changed' : ''}">${ico('shield-check', 30)}<b>${enabled ? 'Safety Shield' : 'Đã tắt'}</b><small>${r.changed ? 'Đã thay đổi lệnh' : enabled ? 'Giữ nguyên' : 'Truyền thẳng'}</small></div>
 <div class="arrow">${ico('arrow-right', 23)}</div>${card('Gửi đến MetaDrive', b)}</section>
 <div class="layout effects"><section class="paper">
 <div class="row"><h2>Điều kiện tại t</h2>${button('limits', 'Ngưỡng', 'sliders-horizontal', 'flat')}</div>
 ${
   enabled
     ? `<div class="fields">${info('Vận tốc xe', num(d.speed_ms, 2) + ' m/s')}${info('Số vật thể', d.objects ?? '—')}
 ${info('Khoảng cách', d.distance_m != null ? num(d.distance_m, 2) + ' m' : '—')}${info('Lệch ngang', d.lateral_m != null ? num(d.lateral_m, 2) + ' m' : '—')}</div>
 <hr><h3>Quy tắc được kích hoạt</h3>
 ${events.length ? events.map((x) => `<div class="event"><b>${reasons[x.reason] || 'Điều chỉnh'}</b><small>${x.target != null ? 'Tốc độ đích ' + num(x.target, 2) + ' m/s · ' : ''}${x.gap != null ? 'Khoảng bám ' + num(x.gap, 2) + ' m · ' : ''}Lệnh ${pair(x.action)}</small></div>`).join('') : '<p>Không có nhánh điều chỉnh nào được kích hoạt.</p>'}
 <div class="hint">Shield truy vấn vật thể từ mô phỏng. Khoảng cách hiệu dụng có thể khác c[19].</div>`
     : '<p>MetaDrive nhận lệnh của Actor sau ba quy tắc c23. Lớp hỗ trợ ngoài không chạy ở phiên này.</p>'
 }
 </section><section class="paper outcome">
 <h2>Kết quả tại t + 1</h2><div class="twoshots"><div><img src="${img(r.image)}" alt="Đầu vào"><small>Quan sát t</small></div>
 <div><img src="${img(r.next_image)}" alt="Đầu vào kế tiếp"><small>Quan sát t + 1</small></div>
 <div class="values">${info('Tốc độ', num(r.speed, 1) + ' km/h')}${info('Tiến độ', pct(r.route_completion))}</div></div>
 ${info('Thưởng gốc + điều chỉnh', num(r.reward_base) + ' + (' + num(r.reward_shaping) + ')')}
 ${info('Thưởng bước', num(r.reward, 4))}
 ${info('Kết thúc / Cắt ngắn', (r.terminated ? 'Có' : 'Không') + ' / ' + (r.truncated ? 'Có' : 'Không'))}
 <p class="hint">Lệnh thực thi được đưa về RSSM làm lệnh trước cho lần quan sát kế tiếp.</p></section></div></div>`;
}
export function visual() {
  const r = S.v.snap;
  if (!S.v.init) return blank('Chưa có phiên', 'Khởi tạo MetaDrive hoặc chọn một hành trình đã lưu.');
  if (S.page === 1) return live(r);
  if (!r)
    return blank(
      'Đã nhận quan sát đầu tiên',
      'Chạy một bước để ghi đầu vào, quyết định và kết quả của cùng một lượt.',
      true,
    );
  if (!r.trace || !model())
    return blank(
      'Bản ghi thiếu dữ liệu trung gian',
      'Xem ảnh và lệnh ở trang Mô phỏng. Chọn bản ghi từ Studio để xem tensor.',
    );
  if (S.page === 4) return bridge(r);
  if (S.page === 6) return safety(r);
  return diagram(r) + strip(r);
}
export function wireVisual() {
  const r = S.v.snap,
    init = S.v.init;
  if ($('#one')) $('#one').onclick = () => $('#step').click();
  if ($('#about')) {
    $('#big').onclick = () =>
      popup(source() + ' · ' + stepLabel(), `<img src="${img($('#scene').src)}" class="enlarge" alt="">`);
    $('#about').onclick = () =>
      popup(
        'Thông tin phiên',
        info('Phiên', esc(init.session)) +
          info('Hành trình', esc(init.episode)) +
          info('Checkpoint', esc(model()?.sha || '—')) +
          info('Thiết bị khi ghi', esc(model()?.device || '—')) +
          info('Renderer', esc(init.cfg.renderer || '—')) +
          info('Suy luận và đọc tensor', num(r?.inference_ms, 2) + ' ms') +
          info('Bước và ghi dữ liệu', num(r?.duration_ms, 2) + ' ms') +
          info('PyTorch · VRAM cấp phát', r?.vram_mb != null ? num(r.vram_mb, 1) + ' MiB' : '—') +
          info('Thư mục ghi', esc(init.folder || 'Không lưu')),
      );
  }
  if (!r?.trace) return;
  enableGraph(r);
  const rail = $('.sensorGrid');
  if (rail) {
    rail.scrollTop = S.scroll || 0;
    rail.onscroll = () => {
      S.scroll = rail.scrollTop;
    };
    rail.onclick = (e) => {
      const target = e.target.closest('[data-sensor]');
      if (!target) return;
      S.sensor = +target.dataset.sensor;
      S.scroll = rail.scrollTop;
      $('#stage').innerHTML = bridge(S.v.snap);
      wireVisual();
    };
    $('#features').onclick = () =>
      popup(
        'x = [hₜ, vec(zₜ), c̃ₜ]',
        `<div class="numbers">${Array.from(values(r.trace.tensors.features), (x, i) => `<span><small>${i}</small> ${num(x, 5)}</span>`).join('')}</div>`,
      );
  }
  if ($('#cnn'))
    $('#cnn').onclick = () => {
      const t = r.trace,
        m = model();
      popup(
        'Hai nhánh của Encoder',
        `<p>Ảnh qua các lớp tích chập 4 × 4, stride 2, padding 1 và ReLU. Các lớp có ${m.channels.join(' → ')} kênh. Sau bước gom trung bình thích ứng về 4 × 4, tensor được trải phẳng và chiếu xuống ${values(t.tensors.visual).length} chiều.</p>
  <p>MLP nhận trực tiếp 23 số đo và tạo ${values(t.tensors.sensors).length} đặc trưng. Nối hai nhánh để có eₜ.</p>
  ${t.cnn_sample ? `<h3>Tám kênh đầu sau bước gom trung bình</h3><div class="fm">${Array.from({ length: 8 }, (_, j) => `<div>${Array.from(values(t.cnn_sample).slice(j * 16, j * 16 + 16), (v) => `<span title="${num(v, 6)}" style="opacity:${0.08 + (0.92 * v) / Math.max(1e-9, t.cnn_sample.max)}"></span>`).join('')}</div>`).join('')}</div>` : '<p>Bản ghi này chỉ lưu kích thước CNN.</p>'}
  ${['visual', 'sensors'].map((k, i) => info(i ? 'Nhánh số đo' : 'Nhánh ảnh', num(t.tensors[k].min) + ' … ' + num(t.tensors[k].max)) + spark(Array.from(values(t.tensors[k])), 640, 52)).join('')}`,
      );
    };
  if ($('#prior'))
    $('#prior').onclick = () => {
      const k = model().classes;
      const soft = (key) => {
        const a = values(r.trace.tensors[key]);
        return Array.from({ length: model().g }, (_, i) => {
          const v = Array.from(a.slice(i * k, i * k + k)),
            b = Math.max(...v);
          const p = v.map((x) => Math.exp(x - b)),
            sum = p.reduce((a, b) => a + b);
          return [v.indexOf(b), 1 / sum];
        });
      };
      const a = soft('prior'),
        b = soft('posterior');
      popup(
        'Lớp có xác suất cao nhất',
        `<p>Mỗi hàng là một nhóm. Phần trăm được tính từ softmax trên logits trong nhóm.</p>
  <table><thead><tr><th>Nhóm</th><th>Prior</th><th>Posterior</th></tr></thead><tbody>${a.map(([id, p], i) => `<tr><td>${i}</td><td>${id} · ${pct(p)}</td><td>${b[i][0]} · ${pct(b[i][1])}</td></tr>`).join('')}</tbody></table>`,
      );
    };
  if ($('#rules'))
    $('#rules').onclick = () =>
      popup(
        'Ba quy tắc trong Actor',
        [
          'Phanh khi bám gần · c[19] < 0,26 và c[20] < −0,02',
          'Hạ ga khi giao cắt · c[22] > 0,22',
          'Khởi hành · c[3] < 0,08, c[19] > 0,30 và c[22] < 0,18',
        ]
          .map((label, i) => info(label, r.trace.rules[i] ? 'Thỏa' : 'Không'))
          .join('') +
          info('Trước / Sau', pair(r.trace.net) + ' → ' + pair(r.trace.actor)) +
          '<p>Điều kiện thỏa vẫn có thể giữ lệnh cũ nếu lệnh đã nằm trong giới hạn.</p>',
      );
  if ($('#limits'))
    $('#limits').onclick = () =>
      popup(
        'Ngưỡng của Safety Shield',
        init.cfg.shield
          ? `<p>Vùng quét dọc từ −1,4 đến ${num(r.detail.distance, 1)} m. Nhánh xe phía trước dùng Δx > 0,5 m và |Δy| < ${num(r.detail.corridor, 2)} m. Bộ lọc còn xét xe nhập làn và quỹ đạo giao cắt.</p>
 <p>Cùng hướng khi cos(Δθ) > 0,45. Khoảng bám bằng ${num(r.detail.min_gap, 1)} + 3 + ${num(r.detail.time_gap, 2)} × v (m). Phanh gấp nếu khoảng cách dưới 5,8 m và v > max(0,5, vₓ − 0,5) m/s.</p>
 <p>Khác hướng, phanh gấp khi d ≤ ${num(r.detail.min_gap + 1.5, 1)} m. Ngoài ngưỡng, tốc độ đích bằng max(0, (d − ${num(r.detail.min_gap + 2.5, 1)}) × 0,35) m/s.</p>
 <p>Giới hạn ga khi v > 4,5 m/s và |lái| > 0,20. Bộ lọc cũng xét vùng giao nhau, hỗ trợ khởi hành dưới 3 m/s và đếm số bước kẹt dưới 0,5 m/s.</p>
 ${info('Vùng giao nhau', r.detail.intersection ? 'Có' : 'Không')}${info('Bước kẹt', r.detail.stuck)}`
          : 'Phiên này tắt hỗ trợ ngoài.',
      );
}
