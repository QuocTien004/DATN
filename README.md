# Ứng dụng Kiến trúc World Model (RSSM) và Actor-Critic cho Bài toán Lái xe Tự động Né Vật cản trong MetaDrive

Mã nguồn khóa luận tốt nghiệp xây dựng hệ thống điều khiển xe tự hành đa phương thức dựa trên **Mô hình Thế giới hồi quy (DreamerV3 RSSM)** kết hợp **Actor-Critic ngoại tuyến có hướng dẫn giá trị** và **Cầu nối Trạng thái Điều khiển 23 chiều (`c23`)**.

---

## 1. Tổng quan Kiến trúc Đề xuất (`c23`)

[Sơ đồ luồng dữ liệu, Actor và Critic](docs/figures/README.md) · [Phân biệt các bộ đệm và bản lưu](docs/ARTIFACTS.md)

c23 cập nhật RSSM từ quan sát thực của MetaDrive ở từng bước. Khi phát lại 11.210 bước tuần 13 bằng phiên bản `8f9e380` và trọng số `5a2ca7c3…`, việc thay mỗi ảnh bằng ảnh đầu chuyến, giữ nguyên số đo và lệnh trước, không làm kênh lệnh nào lệch quá 10⁻⁵. Phép thử chỉ đo độ nhạy trên bản ghi. Mức đóng góp của ảnh khi xe tự lái cần được đánh giá riêng.

1. **Đầu vào đa phương thức:** Ảnh góc nhìn thứ nhất RGB `64×64×3` + Vector trạng thái thân xe `23-D` (`9` động học & làn đường + `10` dẫn đường GPS hai mốc + `4` hình học xe xung quanh C4 Radar & giao cắt 2D CPA).
2. **Khối World Model (DreamerV3 RSSM):**
   - `Dual-Branch Encoder`: Visual CNN (`256-D`) + Sensor MLP (`256-D`) → `e_t ∈ ℝ^512`.
   - `RSSM`: Trạng thái nhớ tất định `GRUCell` (`h_t ∈ ℝ^512`) + Trạng thái ẩn rời rạc `32×32` Categorical One-Hot (`z_t ∈ {0,1}^{1024}`).
   - `4 Đầu giải mã`: Image Decoder (`64×64×3`), State Head (`23-D`), Reward Head (`symlog`) và Continue Head (`Sigmoid`).
3. **Cầu nối Điều khiển 23 chiều (`c23`) & Actor-Critic Ngoại tuyến:**
   - Đóng băng trọng số World Model, truyền thẳng trạng thái chuẩn hóa Z-score `c̃_t ∈ ℝ^23` ghép cùng `[h_t || z_t]` tạo vector đầu vào `1559-D`.
   - Theo cấu hình mặc định của bước 03, pha 3A học giá trị trạng thái trên thang `symlog`. Pha 3B học bắt chước có trọng số, dùng chênh lệch giữa mục tiêu tổng thưởng và dự đoán của Critic. Cả hai đọc cùng dữ liệu `pure_expert`. Bản dùng trong [Studio](docs/DEMO_STUDIO.md) được chọn qua xác thực, học Critic trên dữ liệu off-BC và học Actor bằng BC với trọng số bằng nhau.
   - Khi đánh giá c23, lệnh từ mạng đi qua ba quy tắc trong Actor rồi mới qua Safety Shield nếu được bật. Tệp có chữ `pure` lưu kết quả tắt Shield ngoài. PPO đối chứng không dùng ba quy tắc của Actor c23.

---

## 2. Cấu trúc Thư mục Dự án (Chuẩn Quy trình Kỹ thuật AI)

Toàn bộ mã nguồn được phân tầng rõ ràng: **ở cấp gốc của mỗi package (`models/`, `training/`, `evaluation/`, `configs/`) chỉ chứa đúng các module cốt lõi của mô hình chính `c23`**; toàn bộ các phương pháp đối chứng và thử nghiệm mở rộng được tách riêng vào thư mục con `baselines/` và `experimental/` (hoặc `experiments/`).

```text
worldmodel-metadrive/
├── configs/                         # [CẤU HÌNH YAML]
│   ├── env_metadrive.yaml           # ★ Môi trường chuẩn 23D (RGB 64x64 + 23D Ego/GPS/C4-Radar)
│   ├── world_model.yaml             # ★ Siêu tham số kiến trúc & hàm mất mát DreamerV3 RSSM
│   ├── c23_offline_ac.yaml          # ★ Siêu tham số huấn luyện 2 pha Critic & Actor (c23)
│   ├── train.yaml                   # ★ Cấu hình chung cho thu thập dữ liệu & đánh giá 20 map test
│   ├── baselines/                   # Cấu hình mô hình đối chứng (ppo.yaml)
│   └── experiments/                 # Cấu hình mở rộng (giao thông dày 0.25, pilot ngắn)
│
├── envs/                            # [MÔI TRƯỜNG & TRÍCH XUẤT ĐẶC TRƯNG]
│   ├── metadrive_wrapper.py         # ★ Bọc môi trường MetaDrive, trích xuất ảnh 64x64 & vector 23D
│   └── reward.py                    # ★ Thiết kế hàm thưởng tiến độ, bám làn & phạt va chạm
│
├── models/                          # [KIẾN TRÚC MẠNG NƠ-RON]
│   ├── encoder.py                   # ★ Dual-Branch Encoder (Visual CNN + Sensor State MLP -> 512D)
│   ├── rssm.py                      # ★ DreamerV3 RSSM (GRU 512D + 32x32 Categorical Prior/Posterior)
│   ├── decoder.py                   # ★ Transposed-CNN Image Decoder & 23D State Head
│   ├── predictors.py                # ★ Symlog Reward Head & Continue Head
│   ├── world_model.py               # ★ Lắp ráp & nạp checkpoint khối World Model
│   ├── actor_critic.py              # ★ Actor & Critic (1559D) + Cầu nối chuẩn hóa Z-score c23
│   ├── baselines/                   # Kiến trúc đối chứng: Model-Free Multimodal PPO (ppo_agent.py)
│   └── experimental/                # Các nhánh thử nghiệm phụ 19D (continuous_state, control_state)
│
├── training/                        # [THUẬT TOÁN HUẤN LUYỆN]
│   ├── collect.py                   # ★ Bước 1: Thu thập quỹ đạo tương tác vào ReplayBuffer
│   ├── batches.py                   # ★ Chuẩn hóa batch chuỗi thời gian (B, T, ...)
│   ├── train_world_model.py         # ★ Bước 2: Tối ưu hàm mất mát tổng hợp World Model
│   ├── posterior.py                 # ★ Bước 3: Trích xuất chuỗi trạng thái ẩn hậu nghiệm [h_t, z_t]
│   ├── imitation.py                 # ★ Bước 3: Tính symlog(G_t) & cập nhật Critic-Guided Actor
│   ├── baselines/                   # Thuật toán đối chứng (ppo_trainer, online_trainer, train_agent)
│   └── experimental/                # Bộ dò phanh & chẩn đoán phụ (brake_probe, continuous_*)
│
├── evaluation/                      # [ĐÁNH GIÁ VÒNG KÍN & AN TOÀN]
│   ├── evaluate.py                  # ★ Suy luận chính sách ẩn hồi quy (LatentActorPolicy) & vòng lặp eval
│   ├── safety_shield.py             # ★ Khiên an toàn tránh va chạm thích nghi (ACC/AEB & giao cắt CPA)
│   ├── metrics.py                   # ★ Tính toán Success, Route Completion, Crash, Out-of-Road, Return
│   ├── results/                     # Kết quả đánh giá JSON chuẩn trên tập bản đồ kiểm thử
│   └── experimental/                # Công cụ kiểm định chẩn đoán lịch sử (p1_p4_diagnostics.py)
│
├── scripts/                         # [ĐIỂM VÀO THỰC THI CLI]
│   ├── c23_pipeline/                # ★ QUY TRÌNH HUẤN LUYỆN & VẬN HÀNH CHÍNH CỦA BẢN c23 (01 -> 05)
│   │   ├── 01_collect_data.py           # Bước 1: Thu thập dữ liệu 23D (mixed_expert & pure_expert)
│   │   ├── 02_train_world_model.py      # Bước 2: Huấn luyện World Model 23D
│   │   ├── 03_train_actor_critic_c23.py # Bước 3: Huấn luyện Critic Warm-up & Critic-Guided Actor (c23)
│   │   ├── 04_evaluate_c23.py           # Bước 4: Đánh giá theo cặp bản đồ và cùng giới hạn bước
│   │   └── 05_demo_3d_metadrive.py      # Bước 5: Mô phỏng trực tiếp trên cửa sổ 3D MetaDrive
│   ├── baselines/                   # Huấn luyện đối chứng & Ablation (PPO, Online Dreamer, Latent-only, c19)
│   ├── experiments/                 # Thử nghiệm sau c23 (dense_traffic/, brake_probe/, legacy_p1_p4/)
│   ├── tools/                       # Công cụ vẽ đồ thị, xem trước dữ liệu, kiểm tra runtime
│   └── demo_ui.py                   # Khởi chạy giao diện Web trực quan hóa Gradio 4 Tab
│
├── demo_ui/                         # [GIAO DIỆN TRỰC QUAN HÓA GRADIO] Mô phỏng, thử đầu vào, Replay & Thống kê
├── demo_samples/                    # Mẫu ảnh 64x64 & vector JSON thực tế dùng thử nghiệm trên Tab 2 Demo UI
├── utils/                           # Tiện ích nền tảng (ReplayBuffer, Checkpoint I/O, Logger, Seed, Config)
├── tests/                           # Bộ kiểm thử đơn vị & tích hợp tự động (unittest)
└── docs/                            # Tài liệu hướng dẫn kỹ thuật, biểu đồ (docs/figures/) & lưu trữ (docs/archive/)
```

---

## 3. Quy trình 5 Bước Huấn luyện & Vận hành Bản Chính (`c23`)

Các lệnh sau minh họa một lần huấn luyện mới. Dùng đường dẫn trống để giữ các tệp gốc. Lệnh mẫu dùng 25.000 bước chuyên gia. Hồ sơ học bắt chước trong hai tệp c23 được kiểm tra ghi 6.000 bước. Các JSON cũ thiếu mã băm trọng số nên chưa thể gán kết quả ở mục 4 cho lần chạy mẫu. Xem [hướng dẫn huấn luyện](docs/TRAINING_GUIDE.md).

### Bước 01 — Thu thập dữ liệu đa phương thức 23D
```bash
# 1a. Bước 02 dùng dữ liệu hỗn hợp, xác suất 0,8 chọn chuyên gia kèm nhiễu lái.
python scripts/c23_pipeline/01_collect_data.py \
    --config configs/train.yaml --env-config configs/env_metadrive.yaml \
    --policy mixed_expert --steps 20000 --out data/replay_buffer/bootstrap_23d.npz

# 1b. Bước 03 dùng chuyên gia xác định cho cả pha 3A và 3B.
python scripts/c23_pipeline/01_collect_data.py \
    --config configs/train.yaml --env-config configs/env_metadrive.yaml \
    --policy pure_expert --steps 25000 --out data/replay_buffer/expert_23d_25k.npz
```

### Bước 02 — Huấn luyện khối World Model (Encoder + RSSM + 4 Heads)
```bash
python scripts/c23_pipeline/02_train_world_model.py \
    --config configs/train.yaml --env-config configs/env_metadrive.yaml --wm-config configs/world_model.yaml \
    --buffer data/replay_buffer/bootstrap_23d.npz \
    --ckpt-dir checkpoints/wm_23d --log-dir logs/wm_23d \
    --updates 5000 --batch-size 8 --seq-len 32 --device cuda
```

### Bước 03 — Huấn luyện Ngoại tuyến Critic Warm-up & Critic-Guided Actor (`c23`)
```bash
python scripts/c23_pipeline/03_train_actor_critic_c23.py \
    --config configs/c23_offline_ac.yaml \
    --wm-checkpoint checkpoints/wm_23d/world_model/latest.pt \
    --expert-buffer data/replay_buffer/expert_23d_25k.npz \
    --out-checkpoint checkpoints/critic_warmup/c23_retrained.pt \
    --device cuda
```

### Bước 04 — Đánh giá trên cùng 20 bản đồ (`seeds 10000–10019`)
```bash
# 4a. Tắt hỗ trợ ngoài, giữ các quy tắc trong Actor.
python scripts/c23_pipeline/04_evaluate_c23.py \
    --checkpoint checkpoints/critic_warmup/c23_retrained.pt \
    --episodes 20 --start-seed 10000 --horizon 1400 --device cuda \
    --output logs/eval_c23_pure.json

# Đánh giá kết hợp Khiên An toàn Thích nghi (c23 + Safety Shield):
python scripts/c23_pipeline/04_evaluate_c23.py \
    --checkpoint checkpoints/critic_warmup/c23_retrained.pt \
    --safety-shield --episodes 20 --start-seed 10000 --horizon 1400 --device cuda \
    --output logs/eval_c23_shield.json
```

### Bước 05 — Chạy Mô phỏng 3D Trực tiếp hoặc Giao diện Web Gradio
```bash
# Mở cửa sổ mô phỏng 3D trực tiếp trên MetaDrive:
python scripts/c23_pipeline/05_demo_3d_metadrive.py --checkpoint checkpoints/critic_warmup/c23_retrained.pt --safety-shield --seed 10000 --horizon 1400

# Hoặc mở giao diện Web Gradio (Mô phỏng, Thử đầu vào RSSM, Replay CPU, Thống kê):
python scripts/demo_ui.py
```

---

## 4. Kết quả đánh giá

### Đối chứng trong Studio trên các mã 73100–73119

Mỗi cấu hình chạy 20 lượt với giới hạn 1.400 bước, mật độ giao thông 0,10 và xác suất tai nạn 0. Trường `provenance` trong các tệp JSON ghi phiên bản mã `8f9e380`, trọng số c23 `156d63d6…` và PPO ở bước 184.320.

| Số lượt về đích | Tắt Shield ngoài | Bật Shield ngoài |
|---|---:|---:|
| c23 | [12/20](evaluation/results/c23_73100_pure.json) | [14/20](evaluation/results/c23_73100_shield.json) |
| PPO | [8/20](evaluation/results/ppo_73100_pure.json) | [14/20](evaluation/results/ppo_73100_shield.json) |

Khi tái lập, dùng ngưỡng ngang 2,25 m và khoảng thời gian bám xe 0,55 s. [Mã khiên của lần chạy](https://github.com/QuocTien004/DATN/blob/8f9e3800f12bedb0c990241fd114191b57b796e6/evaluation/safety_shield.py#L129-L170) dùng trực tiếp hai hằng số này dù thuộc tính lưu trong `shield_config` ghi 2,4 và 1,2. Bước 04 hiện dùng các ngưỡng thực tế làm mặc định.

Trên các mã 10000–10019 từng dùng để chọn PPO, c23 của Studio về đích [15/20 khi tắt](evaluation/results/c23_10000_pure.json) và [18/20 khi bật](evaluation/results/c23_10000_shield.json). Hai tệp này thuộc lần chạy riêng, tách khỏi bảng lịch sử bên dưới.

### Kết quả lịch sử từ các tệp `baseline_*.json`

Mỗi cấu hình có một lượt trên mỗi mã 10000–10019, tối đa 1.400 bước. Tính lại bảng bằng `python scripts/tools/summarize_c23.py`. Hai cột cuối đếm riêng các cờ `crash_vehicle` và `out_of_road`.

| Hệ thống | Shield ngoài | Về đích | Tiến độ trung bình | Va chạm xe | Ra khỏi đường |
|---|---|---:|---:|---:|---:|
| [c23](evaluation/results/baseline_c23_pure.json) | Tắt | 17/20 | 89,76% | 3 | 0 |
| [c23](evaluation/results/baseline_c23_shield.json) | Bật | 19/20 | 96,36% | 1 | 0 |
| [PPO](evaluation/results/baseline_ppo_pure.json) | Tắt | 5/20 | 57,03% | 8 | 7 |
| [PPO](evaluation/results/baseline_ppo_shield.json) | Bật | 19/20 | 96,72% | 0 | 1 |

Với c23, ba mã 10002, 10012, 10019 chuyển từ va chạm sang về đích. Mã 10016 đổi theo chiều ngược lại. Tiến độ tăng trung bình 6,60 điểm phần trăm. Trên 16 cặp cùng về đích, bật hỗ trợ kéo dài trung bình 97,75 bước.

Các tệp c23 và PPO được lưu lần lượt ở `082c7fa` và `f1efcc2`. Bộ 20 bản đồ cũng đã được dùng để chọn mốc PPO 184.320. So sánh này mô tả hai hệ thống trên các mã đã biết. Các thí nghiệm 19 chiều và học trực tuyến được [trình bày riêng](docs/EXPERIMENTAL_EVALUATION.md).

---

## 5. Kiểm thử Tự động & Tài liệu Tham khảo

Chạy toàn bộ unit tests kiểm tra kiến trúc mạng, luồng gradient, ReplayBuffer, Safety Shield và giao diện Demo (không yêu cầu có sẵn dữ liệu hay checkpoint):

```bash
python -m unittest discover -s tests -v
```

- [Hướng dẫn chi tiết quy trình huấn luyện `c23`, Baselines & Thực nghiệm mở rộng](docs/TRAINING_GUIDE.md)
- [Hướng dẫn sử dụng giao diện Gradio Demo UI](docs/DEMO_UI.md)
- [Tài liệu Khiên an toàn thích nghi & Demo 3D](docs/SAFETY_SHIELD_AND_DEMO_GUIDE.md)
- [Quy chuẩn đánh giá thực nghiệm](docs/EXPERIMENTAL_EVALUATION.md)
- [Đặc tả định dạng dữ liệu & hợp đồng Checkpoint](docs/ARTIFACTS.md)
