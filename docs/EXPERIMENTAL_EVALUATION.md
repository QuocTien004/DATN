# Eval thử nghiệm observation23 và traffic shield

Quy trình [c23](TRAINING_GUIDE.md) dùng `configs/env_metadrive.yaml` với `state_dim: 23`. Các thí nghiệm cũ dùng 19 số đo. Bốn số đo bổ sung được tính từ thông tin đối tượng của trình mô phỏng. Giữ nguyên số chiều và nguồn trạng thái của checkpoint.

## Hợp đồng quan sát

Checkpoint c23 đã audit dùng Actor `control_state_source=observed`, không có
continuous RSSM. Dùng được cho eval BC có observation. Việc load thành công
không cung cấp state23 tương lai trong imagination và không mở quyền RL.

## Lệnh kiểm chứng

Chạy từ root với môi trường đã setup theo [TRAINING_GUIDE](TRAINING_GUIDE.md).
`ARTIFACTS/policy.pt` là placeholder cho checkpoint có đủ metadata và weights.

```bash
python scripts/c23_pipeline/04_evaluate_c23.py --checkpoint ARTIFACTS/policy.pt --device cpu \
  --episodes 10 --start-seed 10000 --horizon 1000 --output OUTPUT/pure.json

python scripts/c23_pipeline/04_evaluate_c23.py --checkpoint ARTIFACTS/policy.pt --device cpu \
  --episodes 10 --start-seed 10000 --horizon 1000 --safety-shield --output OUTPUT/shield.json
```

Đây là lệnh có trong source, chưa phải lượt benchmark mới đã chạy. Dùng output
mới, ghi checkpoint/source hash, runtime và toàn bộ config. Cùng map seed chưa
đủ đảm bảo paired nếu global RNG, traffic hoặc runtime khác. Khi có protocol
riêng, giữ map seed tách khỏi seed dùng lặp lại ngẫu nhiên. Chọn thêm maps mới
trước khi gọi kết quả là confirmation.

## Giới hạn shield

Shield là bộ điều khiển quy tắc có thể sửa ga/phanh và cả steering ở tốc độ
thấp. Nó đọc vị trí/vận tốc xe xung quanh, chưa có bảo đảm an toàn. Logic nhận
diện giao lộ theo tên lane và các ngưỡng hiện tại chưa được xác nhận tổng quát.

Wrapper ghi lại action đã can thiệp cho posterior ở bước kế tiếp và reset
trạng thái mỗi episode. JSON đánh dấu `safety_shield` và lưu số bước can thiệp
trong `shield_interventions`. Return luôn cộng reward thật từ môi trường.
Sửa action memory có thể đổi trajectory, nên phải đánh giá lại bản tích hợp.
Không dùng kết quả có shield để mô tả riêng chất lượng Actor hoặc prior.

Bộ 10 mã và bộ 20 mã dùng hai giới hạn bước và mốc mã khác nhau. Đối chiếu [hai giao thức](SAFETY_SHIELD_AND_DEMO_GUIDE.md). Thí nghiệm tách đầu vào 19 chiều dùng mã 42000–42011, hai lần khởi tạo và tối đa 1.000 bước. Số lượt về đích lần lượt là 0/24 khi chỉ dùng trạng thái ẩn, 8/24 khi thêm số đo trực tiếp và 14/24 khi thêm trạng thái ước lượng. Xem [hồ sơ thử nghiệm cũ](archive/P1_P4_AUDIT.md).

## Phát lại và tính lại lệnh

Bản ghi ngày 31/10 trên mã 10000 có 579 bước, trọng số `40f93a39…`, bật hỗ trợ và tiến độ 98,82%. Với cùng đầu vào và lệnh trước, Actor `60b195c` khớp toàn bộ lệnh ở ngưỡng 10⁻⁵. Thay riêng định nghĩa Actor bằng bản `8f9e380` có 50 bước vượt ngưỡng. Lưu cả phiên bản mã khi so sánh hai lần suy luận.

## Thử giữ hành vi đường thưa khi tinh chỉnh c23

Có thể dùng hai Actor làm mẫu cho cùng một Actor đầu ra. Trên đường thưa, mục tiêu là tái hiện ga/phanh của c23 gốc. Trên đường đông, mục tiêu là tái hiện ga/phanh của c23 đã tinh chỉnh. Phép hồi quy chỉ cập nhật hàng ga/phanh ở lớp cuối. Actor chạy với giao diện c23 hiện tại.

Lệnh sau dựng một checkpoint thử nghiệm từ hai tệp đặc trưng **tập train** đã thu. Các đường dẫn trong lệnh là ví dụ.

```bash
python scripts/experiments/brake_probe/refit_c23_throttle.py --base c23.pt \
  --easy-train train_easy.npz --hard-train train_hard.npz \
  --out candidate.pt
```

Mỗi dòng trong NPZ tương ứng một quan sát thực cùng lịch sử RSSM. `x` là đầu vào lớp cuối của **Actor gốc**. `easy` và `hard` là giá trị ga/phanh của hai Actor ngay sau lớp tuyến tính, trước biến đổi biên và các luật phanh. Hai nhóm đóng góp bằng nhau dù số bước khác nhau. Dành các map riêng để đánh giá vòng kín, so sánh đủ ba checkpoint ở cùng seed, mật độ, horizon và chế độ Shield. Theo dõi số lần về đích, quãng đường, va chạm và văng khỏi đường riêng cho từng mật độ trước khi chọn checkpoint.
