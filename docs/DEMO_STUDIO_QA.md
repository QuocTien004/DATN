# c23 Studio · Kết quả kiểm thử ngày 17/12/2026

**Có thể dùng bản ghi trên máy Windows đã kiểm tra.** Chạy Live đã được kiểm tra với MetaDrive và Tesla T4 trên Colab2. Máy Windows hiện tại chưa được xác nhận đủ tài nguyên để chạy Live trong buổi bảo vệ. Nên dùng bản ghi khi chưa chạy thử thành công trên chính máy chiếu.

## Cập nhật bản c23 có xác thực

**Khi đổi nhật ký hoặc cặp đối chứng** — Trên Chrome, đã trì hoãn phản hồi thật của Critic rồi chuyển sang Actor. Biểu đồ cũ biến mất ngay khi chọn tệp. Phản hồi đến trễ không thay thế biểu đồ Actor. Đã kiểm tra thêm khi mở JSONL trên máy, khôi phục sau tệp rỗng, đổi nhanh cặp đánh giá và rời trang rồi quay lại. Có thể kiểm tra lại bằng cách làm chậm mạng trong công cụ nhà phát triển. Sau khi chọn `03_Actor.jsonl`, mốc cuối phải là 2.000 và sai số xác thực xấp xỉ 0,006618.

Bản 156d63d6 đi kèm World Model 5.000 bước. Đã kiểm tra trên Colab2 T4 ở mã 52991, mật độ 0,20 và xác suất tai nạn 1,00. Thử tiến một bước, chạy, dừng tại t = 70, giữ cùng bản chụp qua các trang 03–07, thử thay c[22] ở nhánh riêng, kiểm tra lệnh trước rồi chạy lại và phát lại. Khung cảnh, dữ liệu trung gian và lệnh thực thi trùng khi đọc bước 70 từ bản ghi 77 bước. Bản ghi được dừng thủ công. Đây là minh chứng giao diện trong Chương 4.

Trên Chrome ở 1366 × 768 và 1920 × 1080, Studio đã nạp đúng mã băm, phát lại bước 70 trùng dữ liệu Live, kiểm tra 11 trang, suy luận mẫu trên CPU và hiển thị ba cặp đường học và xác thực. Lệnh `python -m pytest -q tests` chạy thành công 189 bài và 20 kiểm tra con. Có một cảnh báo ngừng hỗ trợ từ thư viện.

Trong đợt T4 riêng gồm 80 lượt, hai chính sách chạy trên 73100–73119, cùng giới hạn 1.400 bước và cùng điều kiện khiên. Tắt khiên, c23 về đích 12/20 và PPO về đích 8/20. Bật khiên, cả hai cùng 14/20. Hai mươi mã có số đo ban đầu trùng giữa bốn lượt nhưng chỉ bốn mã có cả ảnh đầu trùng từng byte. So sánh theo mã, không đồng nhất với phát lại đầu vào giống hệt. Bảng 3.8 của khóa luận ghi chi tiết. Gói c23 Val chỉ chứa số liệu của lần cập nhật này và hai tệp c23 trên 10000–10019.

Các phép đo hiệu năng và so khớp dưới đây thuộc lần kiểm tra cũ với 5a2ca7c3. Chưa kiểm chứng Live trên Windows với bản 156d63d6.

## Phiên bản và bằng chứng của lần thử trước

- `git ls-remote origin refs/heads/main` và HEAD của nhánh làm việc Bao cùng trỏ tới `8f9e3800f12bedb0c990241fd114191b57b796e6`. Phép thử dùng thêm thay đổi sẵn có ở máy, bao gồm chính sách và Shield. Không coi đó là bản Git sạch. Đối chiếu độc lập dùng cùng mã điều khiển tại máy. Thay đổi của Studio trong Shield chỉ ghi điều kiện từ nhánh đang chạy. Hai thiết lập hành lang 2,25 m và thời gian bám 0,55 s đã có trước khi thêm phép ghi.
- Đọc checkpoint gốc của nhóm từ `DoAn/final/worldmodel-metadrive.zip`. Bản thử T4 mang tên `c23.pt`. SHA-256 `5a2ca7c39c850a8b09bbd19c07e01d5f1ee7a0e599896781ab1f563380a39110`. Không cập nhật trọng số. Không huấn luyện lại.
- Colab2 dùng Tesla T4, PyTorch 2.6.0+cu124, MetaDrive và assets 0.4.3. Đã kiểm tra chuỗi renderer `Tesla T4/PCIe/SSE2` qua Panda3D với EGL. Lần chạy ban đầu qua Xvfb chậm hơn đáng kể. CUDA khả dụng riêng lẻ chưa chứng minh renderer dùng GPU.
- Máy cục bộ thử Chrome qua Playwright, CPU Python 3.10.12 trên WSL. Trên Windows thử CMD với Python 3.10 x64, NumPy 1.26.4, Pillow 11.3.0 và PyYAML 6.0.2. Tài nguyên tĩnh, phông và biểu tượng đều cục bộ.

## Kiểm tra hành vi điều khiển

Hai lượt dưới đây bật ghi và Shield, seed hệ thống 0, bản đồ 3 khối, giới hạn 1400 bước, 5 nhịp/lệnh và 0,1 s mô phỏng/lệnh. Mỗi lượt dừng ở 100 bước. Lượt thứ hai lấy seed ngẫu nhiên trước khi khởi tạo. Dùng lại seed thực nhận để kiểm tra độc lập.

| Seed | Mật độ | Tai nạn | Ảnh khớp từng phần tử | max Δ tuyệt đối của c | max Δ tuyệt đối của lệnh | Bước Shield đổi lệnh |
|---|---:|---:|---:|---:|---:|---:|
| 10000 | 0,10 | 0 | 100/100 | 0 | 0 | 0 |
| 52991 | 0,20 | 1 | 100/100 | 0 | 0 | 6 |

1. `long.py` gọi bản sao chính sách trên cùng quan sát và Shield riêng. Kiểm tra lệnh Actor, lệnh gửi xe và `torch.equal` cho h, z ở từng bước. Đối chiếu lệnh trước, ảnh đầu vào và khung trình chiếu với đầu ra bước liền trước. Tại t = 2 của mỗi lượt, suy luận mẫu Live nguyên trạng trả lại cùng trace.
2. `compare0.py` khởi tạo lại môi trường, dùng `SafeLatentActorPolicy`, không gắn camera trình chiếu và bộ thu Studio. So ảnh uint8, số đo float32 và lệnh thực thi với từng dòng đã ghi. `base0.log` có hai dòng RESULT. Hai lượt trên chỉ kiểm tra sự nhất quán trong cấu hình đã thử, không chứng minh tính bất biến với mọi bản đồ, renderer hoặc GPU.
3. Một lượt ngắn khác tắt Shield, mật độ 0,20, xác suất 1, seed ngẫu nhiên 9820. So 12 bước với Actor trực tiếp. Lượt kiểm tra ban đầu bật Shield tại 10000 cũng chạy 12 bước. Xem `test.log`.
4. Sau khi chuyển phần dữ liệu lớn sang tệp riêng cho từng bước, Playwright chạy lại Live tại 52991. Ghi 75 bước, dừng do người sử dụng. Ở `70 → 71`, chuyển trang 03–07 giữ nguyên toàn bộ snapshot. Dùng bước hiện tại để sửa c[22], kết quả phiên chính không đổi. Tiến một bước sử dụng đúng lệnh trước. Tiếp tục, tạm dừng, reset cùng seed khác episode, dừng về idle. Đọc lại đúng trace, khung JPEG và lệnh của bước đã kiểm. Xem `testnew.log`.
5. Bản ghi bàn giao `T4_52991` gồm 75 bước. Thử nhập ZIP và duyệt đủ 75 bước trên CPU, kiểm tra mã băm, liên tục của ảnh, vector và lệnh trước qua 74 cặp. Shield đổi lệnh ở 69, 70, 71. Bước 69 có lệnh ga/phanh −0,04496036 → −1, nhánh `cross`, khoảng cách hiệu dụng 8,10 m. Sau bước, tốc độ 12,11 km/h, thưởng 0,45283. Không được suy luận rằng nếu bỏ Shield xe chắc chắn sẽ va chạm.

## Hiệu năng trên hai lượt 100 bước

| Seed | Trung vị vòng chính sách + môi trường đối chứng | Trung vị bước Studio | RSS lớn nhất đã lấy mẫu | RSS sau đóng môi trường | CUDA do PyTorch cấp phát |
|---|---:|---:|---:|---:|---:|
| 10000 | 17,49 ms | 45,00 ms | 4516,0 MiB | 1648,9 MiB | 46,8 MiB |
| 52991 | 59,86 ms | 70,88 ms | 4718,2 MiB | 1857,9 MiB | 46,8 MiB |

`duration_ms` đo từ đầu hàm step đến sau ghi và đóng gói ảnh. Hai lượt này dùng định dạng ghi đầu tiên. Đối chứng đo chính sách và env.step, không ghi hành trình. Khoảng chênh bao gồm cảnh 896 × 504, tensor, đọc Critic, đóng gói và I/O. Không tách được riêng chi phí từng phần. Thời gian chưa tính vận chuyển HTTP, vẽ trình duyệt hoặc thời gian chờ nhịp phát. Ở lần Playwright sau, riêng bước 70 ghi nhận 116,53 ms. Có thể trễ nhịp 1×, đặc biệt khi ghi. MetaDrive cảnh báo kích thước camera trình chiếu. 2× là mục tiêu, không cam kết FPS.

RSS là bộ nhớ tiến trình thử còn giữ mô hình và biến đối chứng. Số CUDA dựa trên `torch.cuda.memory_allocated()`, không bao gồm toàn bộ driver, cache và đồ họa. Chưa đo tổng VRAM, chưa chạy nhiều giờ để loại trừ rò rỉ. Windows dùng Intel Iris Xe. Phiên WSL thử Live cục bộ không đủ RAM. Chưa có số đo Live ổn định trên máy Windows đó.

## Kiểm thử ứng dụng

| Phạm vi | Đã kiểm tra |
|---|---|
| Cấu hình | Seed cố định, ngẫu nhiên, đổi mật độ, xác suất 0 và 1, bật/tắt Shield, từ chối sai kiểu và ngoài miền |
| Camera | Khung đầu, khung mới sau chạy, liên tục giữa các bước, phân biệt ảnh mô hình với camera phía sau. So được đầu vào policy gốc khi bỏ camera |
| Điều khiển trình duyệt | Khởi tạo, chạy, 2×, dừng tạm, chạy một bước, tiếp tục, khởi động lại và đóng. Nút Can thiệp đầu tìm t = 69 trên cả hai kích thước |
| Đồ thị | Nhấn 6 khối quan sát, 8 khối RSSM và 8 khối Actor–Critic. Phóng 125% và thu lại. Phát chậm có cạnh hoạt động. Sửa lỗi chuyển mảng float sang chuỗi ở Xem số. Kiểm tra 512 số embedding, 1024 số z và 2 lệnh Actor, không còn NaN trong cửa sổ này |
| Đầu vào riêng | Mẫu có sẵn, sửa số, lấy bước Live, tải PNG thật, từ chối dãy thiếu, nhận đủ 23 số. Kiểm tra trùng snapshot trước/sau. Unit test kiểm tra ảnh sai kích thước, ảnh xám, vector 19D, vô hạn và ngoài miền |
| Phát lại | Kiểm tra định dạng cũ, ghi mới, tệp trung gian sai băm và chế độ chỉ đọc không khởi tạo tiến trình AI. Nhập ZIP, nhảy đến can thiệp, xuất ZIP bằng trình duyệt và đối chiếu đủ 152 tệp bên trong theo byte |
| Đối chứng | Mở hai tệp c23/PPO và bốn nhật ký lịch sử. Kiểm tra chuyển trục, chỉ số và mở tệp PPO ngoài. Với `eval/success_rate` có 11 dòng đủ hai giá trị trong 102 dòng. Không biến dòng cập nhật thành một lượt kiểm thử |
| Windows | Máy chủ CMD chạy thử bằng PowerShell. Thử thêm ở thư mục giải nén sạch, tự cài ba wheel bằng `--no-index`, mở mẫu qua HTTP và xác nhận t = 69, seed 52991, changed, ga/phanh −1. Chưa thử trực tiếp trên máy chiếu |
| Hồi quy | `python -m pytest -q` qua 188 bài và 20 subtest. Một cảnh báo deprecation từ FastAPI/OpenTelemetry của bản Gradio. 9 bài trong `tests/test_demo_studio.py`. Phần Gradio được kiểm qua bộ test, chưa xác nhận tương tác Live toàn bộ trên Windows |

Ảnh chụp 11 trang × 2 kích thước, hai cửa sổ chi tiết mỗi kích thước, thêm cảnh Live, tensor và biểu đồ. Ở Chrome mặc định, không đo được tràn ngang/dọc trong khung chính, thanh điều hướng và vùng đồ thị ở 22 màn hình chính. Có cuộn chủ đích khi mở bảng dài, xem nhiều số hoặc thu phóng. Bản chụp CPU dùng Replay cho 02–07 và 09. Trang 08 chạy mô hình CPU riêng. Ảnh Live được chụp bằng Chromium trên T4 trước thay đổi ở nút Replay, phần xem mảng số, đồ thị log và xử lý timeout. Không tuyên bố đã chạy lại GPU sau những thay đổi đó.

## Phạm vi khoa học và tài liệu

- Bốn tệp `logs/lich_su` là bản sao nguyên nội dung nhật ký đã lưu của nhóm. Tệp WM có 251 dòng, c23 critic-guided 2000 dòng, hard-finetune 34 dòng và PPO 102 dòng. Không gán các log này cho checkpoint đang mở. Biểu đồ dùng đúng cặp trường số do người dùng chọn. Các tệp đánh giá trong `evaluation/results` cũng là kết quả cũ. Không phát sinh bộ validation mới.
- Bản c23 có luật nội bộ ngay cả khi Shield tắt. Việc một số chỉ số hai hệ thống bằng nhau khi bật hỗ trợ không đủ căn cứ nói c23 + Shield vượt PPO + Shield. Các lượt kiểm tra Studio cũng không đánh giá khả năng lái xe ngoài mô phỏng.

## Tái kiểm tra

Dùng gói nguồn, checkpoint và các bước ở [hướng dẫn](DEMO_STUDIO.md). Để chạy bộ test, cài môi trường đầy đủ của dự án cùng `requirements-ui.txt`, pytest và httpx, sau đó chạy `python -m pytest -q tests` ở thư mục gốc. Không có checkpoint sẽ bỏ qua bài so trọng số thật. Kịch bản Playwright trong gói bằng chứng chỉ dùng trên máy chủ thử riêng vì có lệnh Dừng và Reset. Các script kiểm tra Colab được giữ theo phiên gốc. Muốn lặp với cùng seed cần dùng 52991 thay lựa chọn ngẫu nhiên và trỏ đến đúng hai thư mục lượt chạy mới. Không chạy lại quy trình huấn luyện.
