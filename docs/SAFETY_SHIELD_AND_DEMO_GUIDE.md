# c23, Safety Shield và mô phỏng 3D

Quy trình c23 ở [hướng dẫn huấn luyện](TRAINING_GUIDE.md) dùng [cấu hình ngoại tuyến](../configs/c23_offline_ac.yaml). Các mục bên dưới phân biệt cách chạy mới với kết quả đã lưu. [Bản hướng dẫn cũ ở 8f9e380](https://github.com/QuocTien004/DATN/blob/8f9e3800f12bedb0c990241fd114191b57b796e6/docs/SAFETY_SHIELD_AND_DEMO_GUIDE.md) phục vụ tra cứu lịch sử.

## Dữ liệu và huấn luyện

- **Bước 02.** Ví dụ dùng 20.000 chuyển tiếp hỗn hợp. Encoder kết hợp ảnh RGB 64 × 64 và 23 số đo. RSSM cập nhật bộ nhớ từ trạng thái trước, lệnh trước và quan sát mới. Bản lưu mô hình thế giới đã kiểm ở mốc 5.000 cập nhật. Hàm mất mát gồm tái tạo ảnh và số đo bằng sai số bình phương, dự đoán thưởng, dự đoán tiếp diễn và KL. Phép biến đổi symlog áp dụng cho mục tiêu thưởng. Đầu thưởng khi học nhận trạng thái đã cập nhật từ quan sát kế tiếp.
- **Bước 03.** Hai pha dùng cùng bộ chuyên gia 23 chiều có mã băm hợp lệ. Mô hình thế giới được giữ cố định. Critic học mục tiêu tổng thưởng chiết khấu với γ = 0,997. Actor học hai kênh lệnh theo [công thức có trọng số](figures/README.md). Tệp 25.000 bước trong ví dụ và tệp 6.000 bước trong hồ sơ BC có [mã nhận dạng riêng](ARTIFACTS.md).
- **Nhánh thử nghiệm cũ.** [Huấn luyện Critic ngoại tuyến](../scripts/baselines/pretrain_critic_offline.py) có đường đọc dữ liệu 19 chiều và đệm thêm bốn giá trị. Bước 03 của c23 yêu cầu đúng 23 chiều và kiểm tra nguồn lệnh trước khi học. Đệm số không khôi phục được thông tin về xe xung quanh.

## Từ lệnh mạng đến lệnh thực thi

Trong [Actor.forward](../models/actor_critic.py), c23 ở chế độ đánh giá có ba quy tắc sau đầu ra mạng. Chúng giới hạn ga khi áp sát xe trước, giảm ga khi có nguy cơ giao cắt và hỗ trợ khởi hành khi đường thoáng. Khi tắt hỗ trợ ngoài, MetaDrive nhận lệnh sau ba quy tắc này.

Khi bật `--safety-shield`, [bộ điều khiển ngoài](../evaluation/safety_shield.py) đọc cả thông tin phương tiện từ trình mô phỏng. Bộ lọc chọn xe có khoảng cách hiệu dụng nhỏ nhất trong các ứng viên. Nhánh thông thường dùng khoảng cách dọc tối thiểu 0,6 m. Nhánh phụ CPA tại giao lộ dùng khoảng cách theo cả hai trục, trừ 1,2 m rồi lấy tối thiểu 1 m. Với xe cùng hướng, khoảng bám mong muốn bằng `min_gap + 3 + tốc_độ_mỗi_giây × time_gap`, trong đó tốc độ tính bằng m/s.

| Tham số bước 04 | Mặc định hiệu lực | Tác dụng |
|---|---:|---|
| `--corridor-width` | 2,25 m | Ngưỡng trị tuyệt đối độ lệch ngang ở nhánh xét xe phía trước |
| `--time-gap` | 0,55 s | Hệ số vận tốc trong khoảng bám xe cùng hướng |
| `--min-gap` | 5 m | Khoảng đệm dọc cơ sở |
| `--threat-distance` | 28 m | Giới hạn ban đầu khi tìm xe gần nhất |

Ở `8f9e380`, hai tùy chọn đầu hiển thị 2,4 và 1,2 nhưng mã dùng cố định 2,25 và 0,55. Bản hiện tại giữ nguyên hành vi mặc định và đọc hai tùy chọn khi truyền giá trị khác. Lệnh sau can thiệp được dùng để cập nhật lịch sử ở bước kế tiếp. Số bước can thiệp chỉ đếm thay đổi của Shield ngoài. Tên Shield không bảo đảm tránh va chạm.

## Mô phỏng và phát lại

Từ thư mục dự án, sau bước 03, dùng đúng tệp đã đánh giá ở bước 04. Ví dụ trên một bản đồ trong giao thức 1.400 bước dùng lệnh sau.

```bash
python scripts/c23_pipeline/05_demo_3d_metadrive.py --checkpoint checkpoints/critic_warmup/c23_retrained.pt --safety-shield --seed 10000 --horizon 1400
```

Bỏ `--safety-shield` để xem c23 khi tắt hỗ trợ ngoài. Dùng `--map` để đổi cấu trúc đường hoặc `--random` để xem một bản đồ khác. Các chuyến minh họa được thống kê riêng. [Giao diện phát lại](DEMO_UI.md) cho phép xem lệnh đã ghi. Khi tính lại lệnh, cần đối chiếu thêm phiên bản mã, trọng số, trạng thái đầu chuyến và lệnh thực thi trước đó.

## Kết quả đã lưu

| Mã lưu | Bản đồ và giới hạn | Tắt hỗ trợ ngoài | Bật hỗ trợ ngoài |
|---|---|---|---|
| `393b569` | 10000–10009, 1.000 bước | [5/10 · 84,46%](https://github.com/QuocTien004/DATN/blob/393b569437d3b16de321f149605d5e625cad9e22/evaluation/baseline_c23_pure.json) | [10/10 · 98,68%](https://github.com/QuocTien004/DATN/blob/393b569437d3b16de321f149605d5e625cad9e22/evaluation/baseline_c23_shield.json) |
| `082c7fa` | 10000–10019, 1.400 bước | [17/20 · 89,76%](../evaluation/results/baseline_c23_pure.json) | [19/20 · 96,36%](../evaluation/results/baseline_c23_shield.json) |

Mỗi ô cho biết số lượt về đích và tiến độ trung bình trên toàn bộ lượt. Hai bộ trùng mười mã, có giới hạn bước khác nhau và thiếu mã băm trọng số theo lượt. Trong bộ 20 mã, 10016 chuyển từ về đích sang va chạm khi bật hỗ trợ. Trung bình số bước tăng 97,75 trên 16 cặp cùng về đích. Loại các chuyến dừng sớm khỏi phép so thời lượng giúp tránh hiểu nhầm xe gặp sự cố sớm là xe chạy nhanh hơn.
