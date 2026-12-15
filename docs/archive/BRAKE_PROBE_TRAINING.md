# Train thử bộ hỗ trợ phanh cho c23

Mục tiêu là giúp xe giảm ga trước tình huống đông xe mà vẫn giữ được kết quả đã học trên đường thưa. Quy trình này học thêm hai thứ từ replay: điểm cảnh báo phanh và một mức giảm ga khi cảnh báo bật. Cả hai nằm trong một file NPZ riêng. Checkpoint c23 gốc tiếp tục điều khiển tay lái và làm đối chứng. Actor, World Model và Critic đều đóng băng.

## Dữ liệu và đầu vào

Xe chạy bằng c23 trong MetaDrive. Tại mỗi bước, chương trình ghi hành động mà expert có Safety Shield đề xuất ở **chính trạng thái đó** để tạo nhãn. Một ví dụ dương được lấy ở thời điểm năm bước trước khi expert bắt đầu phanh liên tiếp ba bước, trong khi c23 phanh yếu hơn. Ví dụ âm là một cửa sổ expert giữ ga hoặc gần như không phanh. Vì vậy “phát hiện đúng” ở đây nghĩa là đoán được hành vi của expert. Muốn biết xe thực sự lái tốt hơn phải chạy đối chứng vòng kín.

Bộ dự báo dùng 23 giá trị trạng thái, phần thay đổi sau năm bước và trạng thái RSSM đã đọc ảnh RGB. Hai tín hiệu bổ sung ước lượng khoảng cách gần nhất và thời gian đến lúc hai xe gần nhau nhất nếu chúng giữ vận tốc hiện tại. Hai tín hiệu này lấy từ mô phỏng MetaDrive và cần có lúc chạy xe. Đầu vào chỉ lấy đến bước đang xét. Expert và các bước tương lai chỉ phục vụ gán nhãn.

## Một lượt thử có giới hạn

Dùng Python 3.10, môi trường chạy được camera MetaDrive và checkpoint c23 từ nguồn tin cậy có Actor nhận state quan sát 23 chiều. Xem [cài đặt và kiểm tra camera](TRAINING_GUIDE.md). Đặt checkpoint tại `artifacts/c23.pt` hoặc thay đường dẫn đó trong lệnh. Chạy từ thư mục gốc repo. Thu replay và lái xe có thể dùng CUDA. Bước fit và chấm replay chạy trên CPU.

```bash
python -m pip install scikit-learn==1.7.2
python scripts/collect_brake_replay.py --checkpoint artifacts/c23.pt --device cuda --start-seed 12000 --maps 32 --out data/brake_train
python scripts/collect_brake_replay.py --checkpoint artifacts/c23.pt --device cuda --start-seed 13000 --maps 8 --out data/brake_screen
python scripts/train_brake_probe.py fit --data data/brake_train --checkpoint checkpoints/brake_cpa.npz --report logs/brake_fit.json
python scripts/train_brake_probe.py fit --without-cpa --data data/brake_train --checkpoint checkpoints/brake_control.npz --report logs/brake_control_fit.json
python scripts/train_brake_probe.py score --data data/brake_screen --checkpoint checkpoints/brake_cpa.npz --report logs/brake_screen.json
python scripts/train_brake_probe.py score --data data/brake_screen --checkpoint checkpoints/brake_control.npz --report logs/brake_control_screen.json
```

Đây là ngân sách đề xuất cho **một lượt thử**. Mỗi seed được chạy hai lần, ở mật độ xe 0,10 và 0,20, tối đa 650 bước thu mỗi episode. Nếu dừng khi đang thu, chạy lại đúng lệnh và thư mục để tiếp tục từ các episode đã ghi xong. Nếu đổi checkpoint, danh sách seed hoặc cấu hình, dùng thư mục mới. Bước fit tạo file mới và lưu ngưỡng từ tập train. Giữ lại cả hai bản để biết hai tín hiệu bổ sung có giúp ích trên map mới không.

## Đọc kết quả và quyết định có chạy xe

| Trường trong JSON | Cách đọc |
|---|---|
| `detected / events` | Tỷ lệ tình huống cần phanh được phát hiện trên đường đông. Cao hơn là tốt hơn. |
| `false_alarms / clear_windows` | Tỷ lệ cảnh báo nhầm trên các đoạn đường thưa có nhãn âm. Thấp hơn là tốt hơn. |
| `ordered / pairs` | Trong từng cặp có tốc độ và độ đánh lái gần nhau, bao nhiêu lần đoạn cần phanh nhận điểm cao hơn đoạn đường thưa. |
| `throttle_offset` | Mức được cộng vào lệnh ga khi kích hoạt. Giá trị nằm từ −0,25 đến 0. Cảnh báo được giữ đến năm bước sau lần kích hoạt gần nhất và nhả dưới 8 km/h. |

Cần ít nhất 10 tình huống phanh, 20 cửa sổ âm và 8 cặp. Mức sàng lọc để **thử lái đối chứng** (`trial_pass`) yêu cầu lần lượt ≥40%, ≤15% và ≥70%. Mức chặt hơn (`strict_pass`) là ≥60%, ≤10% và ≥70%. Đây là tiêu chí nội bộ cho thí nghiệm. Nếu thiếu mẫu hoặc trượt mức thử, lưu hai báo cáo, dừng trước bước chạy xe và giữ c23. Không chọn lại ngưỡng trên tập chấm.

Khi bản dùng tín hiệu khoảng cách đạt mức thử trên tập chấm, trước hết kiểm lại map 10103 từng làm mất một lượt về đích. Dùng cùng checkpoint, map, seed, mật độ và renderer cho hai chính sách.

```bash
python scripts/eval_brake_probe.py --base artifacts/c23.pt --probe checkpoints/brake_cpa.npz --screen-data data/brake_screen --start-seed 10103 --maps 1 --device cuda --out logs/brake_regression
```

Đọc `groups["0.1"]["pass"]` trong `logs/brake_regression/gate.json`. Nếu đường thưa trượt, dừng ứng viên tại đây. Nếu giữ được đường thưa, dùng **map mới thứ ba** cho đánh giá độc lập. Báo riêng trường hợp đã biết 10103, không gộp vào kết quả map mới.

```bash
python scripts/eval_brake_probe.py --base artifacts/c23.pt --probe checkpoints/brake_cpa.npz --screen-data data/brake_screen --start-seed 14000 --maps 8 --device cuda --out logs/brake_paired
```

Mỗi episode có JSON kết quả và NPZ diễn biến ga gốc, ga thực thi, tốc độ, điểm cảnh báo và bước can thiệp. `gate.json` tổng hợp theo mật độ. Bước đánh giá đường thưa dừng thử nghiệm nếu số finish giảm, số va chạm/trật đường tăng hoặc route trung bình giảm hơn 2 điểm phần trăm. Trên đường đông, cần tăng số finish hoặc giữ số finish và tăng ít nhất 3 điểm phần trăm route, đồng thời không tăng số va chạm/trật đường. Đọc thêm từng seed để thấy map nào đổi kết quả. Một lượt vượt điều kiện chỉ đủ để thử lặp lại trên nhóm map độc lập. RL vẫn khóa.

## Mốc đối chiếu khi tái lập

Cùng c23, cùng cách gán nhãn và chọn ngưỡng trên train. Tập chấm dưới đây gồm 8 map 9400–9407, mỗi map chạy ở cả hai mật độ.

| Train | Phát hiện phanh đường đông | Báo nhầm đường thưa | Xếp đúng cặp |
|---|---:|---:|---:|
| 8 map 7300–7307, có hai tín hiệu khoảng cách và thời gian | 10/21 | 13/187 | 17/21 |
| Thêm 8 map 7400–7407, có hai tín hiệu | 8/21 | 8/187 | 18/21 |
| Cùng 16 map, bỏ hai tín hiệu | 2/21 | 8/187 | 17/21 |

Chỉ hàng đầu đủ điều kiện thử lái. Bản học từ 16 map bắt được 11/18 lần phanh trên bộ chấm cũ 8300–8305, nhưng khi sang bộ mới chỉ bắt được 8/21. Vì vậy cần giữ riêng một nhóm map mới để chấm mỗi recipe trước khi chuyển sang chạy xe.

Đối chứng vòng kín cho bản 8 map đã chạy trên 10400–10403, mỗi mật độ 4 map với cả hai chính sách. Trên đường thưa, c23 đạt 70,96% route và bản hỗ trợ đạt 70,99%. Trên đường đông, kết quả lần lượt là 70,91% và 70,88%. Cả hai đều về đích 2/4 ở mỗi mật độ, trật đường 2/4 và không va chạm. Bộ hỗ trợ đã đổi lệnh ga ở 72 bước đường thưa và 180 bước đường đông. Kết quả qua điều kiện giữ đường thưa, trượt điều kiện cải thiện đường đông. Lượt 32 map ở trên dành để huấn luyện và kiểm tra một ứng viên mới. C23 vẫn là checkpoint dùng để chạy mặc định.

Kiểm riêng seed 10103 do đã biết lịch sử va chạm ở mật độ cao. Ở mật độ 0,10, c23 về đích với 98,45% route. Bộ hỗ trợ đổi ga 79 bước, va chạm ở 42,98% route. Theo điều kiện dừng, không chạy tiếp mật độ 0,20 trên seed này. Chưa có ứng viên thay thế c23.

### Kiểm riêng thời gian giữ phanh

Khi đánh giá một checkpoint đã fit, có thể thêm `--hold-steps 0` vào lệnh `eval_brake_probe.py` để nhả phần giảm ga ngay ở bước đầu tiên hết cảnh báo. Giá trị mặc định là 5. Giữ nguyên checkpoint, ngưỡng, mức giảm ga, map và seed giữa hai lượt. Chọn hai thư mục `--out` khác nhau. File `manifest.json` ghi thời gian giữ của lượt đánh giá. Tùy chọn này chỉ áp dụng khi chạy xe.

Để kiểm tra riêng việc giảm ga sớm, giữ `--hold-steps 0` ở cả hai lượt rồi so `--alarm-delay 0` với `--alarm-delay 5`. Mức 5 thực thi tín hiệu sau đúng năm bước, bằng khoảng cách từ quan sát đến nhãn phanh khi train. Trong lúc xe chạy, tín hiệu đến hạn chỉ dựa trên cảnh báo đã ghi ở bước trước. Mỗi episode bắt đầu với hàng đợi trống. Mặc định vẫn là `--hold-steps 5 --alarm-delay 0`.

Trên seed 10103 ở mật độ 0,10, checkpoint phụ fit từ 32 map 12000–12031 đạt 41,82% route với cách mặc định, 43,53% khi nhả ngay và 43,78% khi dời lệnh 5 bước rồi nhả ngay. Cả ba đều va chạm. C23 gốc về đích với 98,45% route trong cả ba lượt đối chứng. Kết quả này chỉ áp dụng cho phép kiểm trên seed đã biết.
