# c23 Studio · MetaDrive

**Mở trên máy bảo vệ** — Giải nén nguyên thư mục, nhấp đúp `Demo_Studio.cmd`. Trình duyệt mở `http://127.0.0.1:7861`. Giữ cửa sổ dòng lệnh trong khi dùng. Một máy chủ phục vụ một phiên dùng chung. Chỉ mở một tab điều khiển.

**Lối vào nhanh trên CPU** — Chọn **Phát lại → VAL_T4_52991 → Can thiệp đầu**. Trang Safety Shield dừng ở `t = 70 → 71`. Chọn Mô phỏng, Quan sát hoặc World Model bên trái để xem đúng bước này. Bản ghi gồm 77 bước thật từ MetaDrive trên Tesla T4. Đã dừng bằng tay để kiểm tra giao diện. Không dùng đoạn ngắn này để tính tỷ lệ thành công.

**Khi lấy mã từ nhánh Bao** — Gói dữ liệu thử riêng `Studio_du_lieu_Val.zip` chứa `demo_runs/VAL_T4_52991`, 6 tệp kết quả trong `evaluation/results` và 3 nhật ký tổng hợp trong `logs/c23_val`. Giải nén ở thư mục chứa `Demo_Studio.cmd`. Gói này đủ để thử Phát lại và Đối chứng trên CPU. Nếu chưa có gói, Studio hiển thị các kết quả trước đó có sẵn trong bản Git. Chạy Live hoặc Thử đầu vào cần thêm checkpoint tin cậy của nhóm theo mục 1.

## 1. Chuẩn bị máy

| Chế độ | Cần có | Phạm vi |
|---|---|---|
| Phát lại | Python 3.10 x64, NumPy, Pillow, PyYAML, bản ghi | Xem và tua, các khối đã ghi, thống kê và đối chứng. Không chạy mô hình |
| Thử đầu vào | Thêm PyTorch, các thư viện của dự án và checkpoint c23 | **Thiết lập → Xác thực**, sau đó mở Thử đầu vào. Dùng được trên CPU |
| Trực tiếp | Thêm MetaDrive 0.4.3, đúng bộ assets, Panda3D và trình điều khiển đồ họa | Tạo môi trường, điều khiển xe từ chính sách thật, ghi hành trình. CUDA tùy máy |

### Windows

Bản ZIP riêng có ba wheel cho CPython 3.10 x64 Windows trong `.tools/studio-wheels`. Trên máy đã có `py -3.10`, tệp CMD tự tạo `.venv-ui` và cài gói phát lại từ thư mục này. Nếu dùng bản Git thiếu wheel, cần mạng ở lần cài đầu. Gói Live dùng môi trường đang kích hoạt có PyTorch và MetaDrive, hoặc `.venv-live`, hoặc `venv` của dự án. Có thể gọi thẳng Python trong môi trường muốn dùng.

Để chuẩn bị **Live** trên máy NVIDIA hỗ trợ CUDA 12.4, chạy một lần từ thư mục gốc trong PowerShell. Đổi bản PyTorch theo driver nếu cần. Dòng cài PyTorch này theo môi trường T4 đã thử. Với CPU, thay địa chỉ cuối dòng bằng `https://download.pytorch.org/whl/cpu`.

```powershell
py -3.10 -m venv .venv-live
.\.venv-live\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv-live\Scripts\python.exe -m pip install -r requirements.txt -r requirements-studio.txt
.\.venv-live\Scripts\python.exe scripts\demo_studio.py
```

Chạy thử đến khi màn hình hiện cảnh và thực hiện ít nhất một bước **trước khi ngắt mạng**. MetaDrive có thể cần tải bộ assets ở lần chạy đầu. Kiểm tra log hiện phiên bản môi trường và assets 0.4.3. Lần sau chỉ cần mở CMD. Không có CDN, máy chủ cloud hay công cụ build JavaScript trong lúc trình diễn. Không dùng `.venv-live` đang cài dở. Nếu gặp trục trặc với môi trường này, có thể chạy trực tiếp `.\.venv-ui\Scripts\python.exe scripts\demo_studio.py --replay-only` sau khi đã tạo môi trường phát lại.

### Python trên hệ điều hành khác

```bash
python -m pip install -r requirements-studio.txt
python scripts/demo_studio.py --replay-only
```

Với Live, dùng môi trường đã cài PyTorch, `requirements.txt` và `requirements-studio.txt` rồi bỏ `--replay-only`. Trên Linux không màn hình, biến `DATN_RENDER_BACKEND=egl` chọn đường p3headlessgl trong wrapper. Xác thực GPU tính toán và renderer riêng. Khi chạy `--no-browser`, mở địa chỉ máy chủ in ra. Có thể chọn `--port 7862` nếu cổng bận, `--checkpoint-dir` để chỉ thư mục trọng số và `--output-dir` để đổi nơi đọc/ghi hành trình. Đường dẫn tương đối tính từ gốc dự án.

### Các tệp cần có

- Bản dùng trong Chương 3 và Chương 4 đặt tại `checkpoints/c23_best_val.pt`. SHA-256 `156d63d6108dc74a3c0facfc8a55af53e65cb9352f970c10d151a1139c15cdf2`. Actor khởi tạo 1, cập nhật 2.000, dùng World Model nhúng tại bước 5.000. Để trống mục WM rời. Studio ưu tiên tên tệp này khi mở phiên mới. Kiểm tra mã băm trên giao diện trước khi chạy. Chỉ nạp tệp tin cậy của nhóm.
- Bản ghi `VAL_T4_52991` dùng c23 mới. Lần can thiệp đầu tại t = 70 có lệnh dọc −0,04973 đổi thành −1. Bộ trọng số cũ 5a2ca7c3 và bản ghi `T4_52991` thuộc lần thử trước. Tên gần giống nhau nên cần kiểm tra thêm mã băm.
- Trang Đối chứng dùng các tệp `*_73100_*.json` để so hai chính sách cùng trạng thái khiên. Hai tệp `c23_10000_*.json` lưu kết quả kiểm thử của c23 trên 10000–10019. Nhật ký trong `logs/c23_val` gồm ba bảng 01_WM, 02_Critic và 03_Actor. Chọn `train_mean` để xem hai đường tại 21 mốc. Mỗi giá trị học là trung bình các lần ghi từ sau mốc trước đến mốc hiện tại. Đường xác thực lấy số đo gốc. Mốc đầu là cập nhật 1. Actor dùng MSE, trục tung của Studio tuyến tính.
- Kiến trúc Studio hỗ trợ c23 dạng `observed`, ảnh 64 × 64 × 3, RSSM phân loại và hai lệnh. Không chọn PPO, actor 19D hay WM đơn lẻ làm checkpoint c23. Trình nạp kiểm tra metadata và trọng số. Checkpoint chỉ chứa Actor-Critic phải đi với WM tương thích.
- Với bản Git, trọng số và `demo_runs` được bỏ qua. Có thể **Nhập bản ghi ZIP** ở Phát lại, hoặc chép cả thư mục một lượt đã ghi vào `demo_runs`. Bản nhập được cấp tên mới. Trong gói bàn giao, mẫu `VAL_T4_52991` đã đặt sẵn.
- Gradio vẫn ở `python scripts/demo_ui.py` và [hướng dẫn cũ](DEMO_UI.md). Dùng `requirements-ui.txt` trong môi trường thích hợp. Dừng Live trong ứng dụng trước khi mở một ứng dụng Live khác.

## 2. Điều khiển phiên

Chọn trực tiếp một trang hoặc dùng mũi tên trái/phải. Thanh dưới giữ nguyên qua các trang. Khi con trỏ ở ngoài ô nhập và nút, **Space** để chạy hoặc tạm dừng, **dấu chấm** để chạy một bước. Nhấn **Esc** đóng cửa sổ chi tiết. Có thể bật toàn màn hình ở góc trên phải.

- **Trực tiếp** chạy liên tục. Các mức 0,25×, 0,5×, 1× và 2× thay đổi lịch phát lệnh. Nhịp mô phỏng vẫn bằng `decision_repeat × physics_world_step_size`. Tốc độ thực bị giới hạn bởi phần cứng.
- **Từng bước** dùng Tạm dừng, sau đó bấm nút một bước. Chờ đồng hồ dừng ở `t → t+1`. Khi vừa khởi tạo, chỉ có quan sát đầu và cảnh đầu, chưa có lệnh hoặc phần thưởng.
- **Chạy lại** khi tạm dừng tạo episode mới với seed vừa chạy, kể cả sau lần chọn ngẫu nhiên. **Dừng** đóng camera, môi trường, bản ghi và tiến trình mô hình. Quay lại Thiết lập để đổi kịch bản. Đóng máy chủ bằng Ctrl+C.
- **Phát chậm** trong sơ đồ yêu cầu tạm dừng và chỉ phát lại các quan hệ trên mẫu đang xem. Nét sáng và ô chuyển động diễn tả hướng dữ liệu. Thời gian hiệu ứng không phải thời gian tính toán của GPU. Dùng ± để thu phóng, chọn một khối để xem dữ liệu và công thức.

## 3. Mười một trang

| Trang | Cách dùng và điều cần phân biệt |
|---|---|
| 01 · Thiết lập | Chọn preset hoặc nhập seed, chọn ngẫu nhiên, chỉnh hai thanh xác suất, bật Shield hoặc ghi hành trình. Nâng cao có số bước, số nhịp mỗi lệnh, seed hệ thống và WM rời. Kiểm tra dò thiết bị. Xác thực nạp checkpoint. Khởi tạo mở cảnh đầu. Bắt đầu chạy ngay. Hình trước khởi tạo có nhãn minh họa |
| 02 · Mô phỏng | Cảnh camera theo xe và kết quả sau lệnh. Đọc tốc độ km/h, lệnh lái và ga/phanh chuẩn hóa, tiến độ, thưởng, sự cố. Xem Thông tin phiên để đối chiếu cấu hình. Lệnh lái không đo bằng độ |
| 03 · Quan sát | Chọn từng khối, xem pixel, nhánh CNN và hai ảnh liên tiếp. Ảnh của AI tách biệt với camera trình chiếu. Giữ thứ tự kênh thực tế mà Encoder nhận |
| 04 · World Model | Chọn lịch sử, phép chiếu, GRU, prior, posterior và z. Bấm Prior và posterior để so phân phối theo nhóm. Màu heatmap thể hiện dấu và biên độ trong từng tensor. Không gán nghĩa vật lý cho từng ô |
| 05 · Cầu nối c23 | Chọn từng c[i] để xem nguồn, giá trị, μ, σ, giá trị chuẩn hóa và số thực sự vào Actor. Xem cả vector ghép |
| 06 · Actor–Critic | So đầu ra MLP, lệnh mạng, lệnh sau quy tắc c23. Nút Quy tắc c23 giải thích điều kiện. Critic chỉ là phép đọc bổ sung sau khi Actor đã chọn lệnh |
| 07 · Safety Shield | Đọc điều kiện tại t, ngưỡng và nhánh đã đi qua, so lệnh Actor với lệnh gửi xe. Tách kết quả t+1. Phát hiện vật thể và thay đổi lệnh là hai thông tin riêng |
| 08 · Thử đầu vào | Xác thực mô hình trước. Chọn mẫu hoặc lấy bước Live đang dừng, sửa số, nhập dãy JSON hay thay ảnh. Chạy suy luận và so hai cột. Khôi phục trả lại mẫu. Không mô phỏng tiếp hoặc chạy Shield từ một ảnh |
| 09 · Phát lại | Chọn bản ghi, tua, phát hoặc nhảy đến Can thiệp đầu nếu tệp có cờ đổi lệnh. Nút này mở trang 07. Có thể xuất/nhập ZIP. Bản ghi cũ chỉ hiện những trường đã được lưu |
| 10 · Đối chứng | Chọn hai tệp trong `evaluation/results`. Xem tỷ lệ, kết quả theo seed và cảnh báo ghép cặp. Có thể xem đường huấn luyện từ `logs/*.jsonl` hoặc mở tệp JSONL trên máy |
| 11 · Hướng dẫn | Tóm tắt cách đọc từng bước, phím tắt và phương án dự phòng |

**Kịch bản đã thử.** Dùng 10000, mật độ 0,10, xác suất tai nạn 0 để xem vận hành ban đầu. Để xem tình huống giao cắt, chọn Tùy chỉnh, seed 52991, mật độ 0,20, xác suất tai nạn 1, Shield bật, giới hạn 1400, 5 nhịp/lệnh và seed hệ thống 0. Thanh xác suất có thể nhấn Home hoặc End để chọn 0 hoặc 1. Đây là tham số của trình sinh môi trường, không phải xác suất xe tự hành sẽ đâm. Preset Có tai nạn đặt 0,25. Khi thay phần cứng hoặc phiên bản, tình huống có thể khác.

## 4. Kiến trúc và luồng dữ liệu

Gradio hiện có vẫn hữu ích cho biểu mẫu, đối chứng và các thao tác cũ. Studio dùng HTML, CSS, JavaScript ES modules, SVG có chiều sâu và Canvas để trực tiếp kiểm soát đồng hồ dùng chung, tương tác từng tensor, thay đổi kích thước và phát chậm. Không cần Node ở máy chạy. Phông Be Vietnam Pro và tập biểu tượng Lucide nằm trong `demo_ui/studio/static` kèm giấy phép.

```text
Trình duyệt · các trang #p1 … #p11 · trạng thái hiển thị S
          │ POST /cmd/*                  ▲ GET /view?after=rev
          ▼                              │ snapshot mới nhất
HTTP loopback · server.py · hàng đợi lệnh nối tiếp · số phiên bản rev
     ├── EpisodeReader ← manifest / steps / ảnh / trace      [Replay]
     ├── analytics.py ← tệp JSON đánh giá và nhật ký         [Đối chứng]
     └── Pipe ↔ một tiến trình riêng khởi tạo bằng spawn    [Live]
                   ├── Simulation → MetaDrive + hai camera → cảnh t+1
                   └── InferenceEngine → chính sách + Capture → trace t
```

```text
Ảnh oₜ ── CNN ── chiếu ─┐          zₜ₋₁, aₜ₋₁ đã gửi ── chiếu ─┐
                         ├─ eₜ                              GRU ← hₜ₋₁
cₜ ────── MLP ──────────┘    └─ posterior ←──────────────── hₜ ── prior
 │                                   │                      │
 │                                  zₜ ─── ghép với ────────┘
 │                                           │
 ├─ chuẩn hóa Actor ──────────────────────── ghép → Actor → quy tắc c23 ─┐
 └─ chuẩn hóa Critic ── ghép cùng hₜ, zₜ → Vₜ (đọc thêm)               │
                        đối tượng và xe tại t ──→ Shield nếu bật ←─────┘
                                                    │ aₜ
                           lệnh trước cho lần sau ←─┴─→ env.step → rₜ, oₜ₊₁, cₜ₊₁
```

Sơ đồ trên ứng với checkpoint đã thử. Các mô-đun tham gia thật được tách như sau.

1. `envs/metadrive_wrapper.py` định dạng camera và ghép 19 số đo của MetaDrive với bốn đặc trưng lân cận. Phiên thử xuất float32 [64,64,3,1]. Wrapper chọn khung cuối, đổi thành uint8 HWC. `evaluation/evaluate.py::LatentActorPolicy` đổi sang float32 [1,3,64,64] và chia 255. Cảnh trình chiếu lấy từ `RGBCamera` bổ sung 896 × 504 gắn theo xe trên cùng đồ thị cảnh. Chỉ ảnh này được đảo BGR để hiển thị rồi nén JPEG. Không thay camera quan sát, không chèn video.
2. `models/encoder.py` tách CNN 32 → 64 → 128 → 256 kênh, chiếu thành 256 số và MLP c23 thành 256 số. Ghép được `eₜ` 512 chiều. Studio giữ tám kênh đầu để xem chi tiết CNN. `models/rssm.py` chiếu `[vec(zₜ₋₁),aₜ₋₁]` từ 1026 xuống 512, rồi cập nhật `hₜ` bằng GRUCell. Prior đọc h mới. Posterior đọc h mới và embedding. Suy luận xác định chọn lớp có xác suất lớn nhất trong từng nhóm để tạo z có 32 × 32 phần tử. Lúc reset, h và lệnh trước bằng 0, mỗi nhóm z ở lớp 0.
3. `models/actor_critic.py` nhận `[hₜ,vec(zₜ),c̃ₜ]` gồm 512 + 1024 + 23 = 1559 số. Nhánh trực tiếp lấy c23 quan sát. Actor chuẩn hóa theo checkpoint và chặn riêng bốn số cuối trong [−2,5, 2,5]. MLP 512 → 512 → 4 cho hai tham số trung bình và hai tham số độ lệch chuẩn. Với checkpoint này `μ = 2 tanh(u/2)` và `a = tanh(μ)` cho quyết định xác định. `PolicyOutput.mean` đã ở miền hành động. Quy tắc xe trước, giao cắt và chống kẹt có thể sửa lệnh ngay trong Actor, kể cả khi tắt Shield.
4. Critic của checkpoint này chuẩn hóa c23 riêng và không chặn bốn số cuối như Actor. `Capture.call` tính giá trị để phân tích sau lời gọi chính sách. Không đưa V vào điều khiển. Không gọi decoder hoặc đầu dự đoán thưởng/tiếp tục để chọn lệnh. Thưởng hiển thị lấy từ bước môi trường qua wrapper.
5. `evaluation/safety_shield.py` nhận xe và các đối tượng từ mô phỏng. Khi bật, Studio ghi các điều kiện bằng đối số tùy chọn `trace` ngay tại nhánh xử lý. `record_executed_action` cập nhật lệnh cho RSSM. Nếu tắt, chính sách đã ghi lệnh Actor. Cùng lệnh đi vào `env.step` theo thứ tự lái, ga/phanh.
6. `scripts/c23_pipeline/01…03` phục vụ thu thập và huấn luyện, `04` đánh giá, `05` là công cụ 3D độc lập. Studio dùng lại thư viện của dự án. Không chạy huấn luyện, tối ưu trọng số hoặc quy trình đánh giá toàn bộ khi đổi trang. Tên checkpoint warmup và metadata khóa RL không chứng minh Actor đã được tối ưu bằng tưởng tượng.

## 5. Đồng bộ, tài nguyên và giới hạn

- `studio/simulation.py` giữ session, episode, cấu hình thực nhận và một lịch sử hồi quy ngay trước bước hiện tại. `studio/trace.py` gắn hook lên chính lần suy luận điều khiển. `torch.inference_mode`, tách tensor, chuyển về CPU, đóng gói float32 và xóa cache. Ứng dụng không chạy lại Actor để giải thích một bước.
- Mỗi lần công bố chứa `oₜ, cₜ, hₜ, zₜ`, lệnh trước, dữ liệu trung gian, đề xuất Actor, giải thích Shield, lệnh thực thi, ảnh kế tiếp, trạng thái xe, cờ dừng và thưởng. Khung lớn là cảnh sau bước. Khung quan sát ở trang 03 là đầu vào lúc chọn lệnh. Khi chưa chạy bước đầu, cảnh là cảnh vừa reset.
- Trình duyệt chờ phiên bản kế tiếp bằng HTTP long polling. Máy chủ giữ bản mới nhất và lịch sử tối đa 32 lệnh cho đồ thị. Có thể bỏ qua khung hiển thị khi máy chậm. Mô phỏng vẫn thực hiện từng bước. Khi chạy liên tục ở trang mô phỏng, phản hồi rút gọn bỏ tensor lớn. Tạm dừng lấy đủ dữ liệu. Nếu mất truy vấn hơn 12 giây, máy chủ tự tạm dừng. Dùng Dừng để giải phóng tài nguyên.
- Mẫu riêng khởi tạo lịch sử rõ ràng. Mẫu Live dùng đúng lịch sử trước bước của phiên đang dừng. Mô hình dùng chung trọng số đóng băng và bản sao ngữ cảnh, kiểm tra lại episode và t. Ảnh phải là PNG/JPEG RGB 8 bit, 64 × 64. Vector gồm 23 giá trị hữu hạn, c[20] và c[21] trong [−1, 1], còn lại trong [0, 1]. Đây là kiểm tra định dạng, không xác nhận một bộ số tạo thành tình huống vật lý khả thi.
- Khi bật ghi, mỗi bước có chỉ mục `steps.jsonl`, quan sát PNG và tệp `frames/*_trace.json` có SHA-256. Có thể đọc trên CPU mà không nạp .pt. Tệp JSONL tối đa 128 MiB, bản nhập ZIP giới hạn 512 MiB cả khi giải nén. Nên ghi đoạn ngắn khi cần chuyển máy. Chế độ Live không tự lưu nếu chưa bật ghi.
- Dữ liệu tại trang Đối chứng đến từ các tệp có sẵn, độc lập với lượt minh họa. Cùng seed và horizon chưa đủ đảm bảo cùng cấu hình, trọng số, cách chọn mô hình hoặc tập kiểm thử độc lập.

## 6. Kịch bản trình diễn gợi ý

1. **Khoảng 30 giây.** Kiểm tra thiết bị và checkpoint, khởi tạo cảnh ở seed đã chọn. Phân biệt ảnh minh họa thiết lập và khung đầu thật.
2. **Khoảng 45 giây.** Bắt đầu ở 1×, tạm dừng trước tình huống giao cắt, tiến một bước. Chỉ rõ t và t+1. Nếu máy không đủ tài nguyên, thông báo dùng Replay và chọn Can thiệp đầu trên bản ghi T4.
3. **Khoảng 90 giây.** Giữ nguyên bước. Mở Quan sát, chỉ vào pixel. Chuyển qua RSSM, phát chậm, xem prior và posterior. Chọn c[19] ở cầu nối và mở vector vào Actor.
4. **Khoảng 60 giây.** Phân biệt lệnh mạng, quy tắc c23 và Shield. Xem lý do đổi lệnh và kết quả tiếp theo. Chỉ rõ vai trò đọc thêm của Critic.
5. **Khoảng 45 giây nếu đã nạp mô hình.** Thử một biến trên mẫu tách biệt, kiểm tra đồng hồ xe đứng yên. Quay về phiên chính, tiến một bước rồi dừng. Khi dùng bản phát lại tối giản, có thể thay phần thử đầu vào bằng Đối chứng.

Xem thêm [báo cáo kiểm thử](DEMO_STUDIO_QA.md) để biết thiết bị, các đầu vào đã chạy và phần còn cần xác nhận trên máy bảo vệ.
