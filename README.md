# Ứng dụng Kiến trúc World Model (RSSM) và Actor-Critic cho Bài toán Lái xe Tự động Né Vật cản trong MetaDrive

Mã nguồn khóa luận tốt nghiệp xây dựng hệ thống điều khiển xe tự hành đa phương thức dựa trên **Mô hình Thế giới hồi quy (DreamerV3 RSSM)** kết hợp **Actor-Critic ngoại tuyến có hướng dẫn giá trị** và **Cầu nối Trạng thái Điều khiển 23 chiều (`c23`)**.

---

## 1. Tổng quan Kiến trúc Đề xuất (`c23`)

![Sơ đồ tổng thể hệ thống c23](docs/figures/arch_0_overall_system.png)

Hệ thống chính **`c23`** tách biệt rõ hai giai đoạn học biểu diễn môi trường và học chính sách điều khiển để tránh sai số tưởng tượng tích lũy (*compounding model error*):

1. **Đầu vào đa phương thức:** Ảnh góc nhìn thứ nhất RGB `64×64×3` + Vector trạng thái thân xe `23-D` (`9` động học & làn đường + `10` dẫn đường GPS hai mốc + `4` hình học xe xung quanh C4 Radar & giao cắt 2D CPA).
2. **Khối World Model (DreamerV3 RSSM):**
   - `Dual-Branch Encoder`: Visual CNN (`256-D`) + Sensor MLP (`256-D`) → `e_t ∈ ℝ^512`.
   - `RSSM`: Trạng thái nhớ tất định `GRUCell` (`h_t ∈ ℝ^512`) + Trạng thái ẩn rời rạc `32×32` Categorical One-Hot (`z_t ∈ {0,1}^{1024}`).
   - `4 Đầu giải mã`: Image Decoder (`64×64×3`), State Head (`23-D`), Reward Head (`symlog`) và Continue Head (`Sigmoid`).
3. **Cầu nối Điều khiển 23 chiều (`c23`) & Actor-Critic Ngoại tuyến:**
   - Đóng băng trọng số World Model, truyền thẳng trạng thái chuẩn hóa Z-score `c̃_t ∈ ℝ^23` ghép cùng `[h_t || z_t]` tạo vector đầu vào `1559-D`.
   - Huấn luyện hai pha: **Pha 3A (Critic Warm-up)** ước lượng `symlog(G_t)` phân biệt an toàn/va chạm → **Pha 3B (Critic-Guided Actor)** học chính sách lái theo trọng số lợi thế `w_t`.
   - Tích hợp lớp **Khiên An toàn Thích nghi (`AdaptiveTrafficAvoidanceShield`)** khi vận hành vòng kín.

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
│   │   ├── 04_evaluate_c23.py           # Bước 4: Đánh giá trên 20 bản đồ kiểm thử độc lập
│   │   └── 05_demo_3d_metadrive.py      # Bước 5: Mô phỏng trực tiếp trên cửa sổ 3D MetaDrive
│   ├── baselines/                   # Huấn luyện đối chứng & Ablation (PPO, Online Dreamer, Latent-only, c19)
│   ├── experiments/                 # Thử nghiệm sau c23 (dense_traffic/, brake_probe/, legacy_p1_p4/)
│   ├── tools/                       # Công cụ vẽ đồ thị, xem trước dữ liệu, kiểm tra runtime
│   └── demo_ui.py                   # Khởi chạy giao diện Web trực quan hóa Gradio 4 Tab
│
├── demo_ui/                         # [GIAO DIỆN TRỰC QUAN HÓA GRADIO] Mô phỏng, thử đầu vào, Replay & Thống kê
├── demo_samples/                    # Mẫu ảnh 64x64 & vector JSON thực tế dùng thử nghiệm trên Tab 2 Demo UI
├── utils/                           # Tiện ích nền tảng (ReplayBuffer, Checkpoint I/O, Logger, Seed, Config)
├── tests/                           # Bộ 176 kiểm thử đơn vị & tích hợp tự động (unittest)
└── docs/                            # Tài liệu hướng dẫn kỹ thuật, biểu đồ (docs/figures/) & lưu trữ (docs/archive/)
```

---

## 3. Quy trình 5 Bước Huấn luyện & Vận hành Bản Chính (`c23`)

Xem chi tiết đầy đủ tại [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md). Tóm tắt quy trình chuẩn từ đầu đến cuối:

### Bước 01 — Thu thập dữ liệu đa phương thức 23D
```bash
# 1a. Dữ liệu pha trộn (80% chuyên gia + 20% ngẫu nhiên/nhiễu) giúp World Model học cả va chạm & lệch làn:
python scripts/c23_pipeline/01_collect_data.py \
    --config configs/train.yaml --env-config configs/env_metadrive.yaml \
    --policy mixed_expert --steps 20000 --out data/replay_buffer/bootstrap_23d.npz

# 1b. Dữ liệu chuyên gia tinh khiết (100% deterministic expert) làm nhãn hành động chuẩn cho Actor-Critic:
python scripts/c23_pipeline/01_collect_data.py \
    --config configs/train.yaml --env-config configs/env_metadrive.yaml \
    --policy pure_expert --steps 25000 --out data/replay_buffer/expert_23d.npz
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
    --expert-buffer data/replay_buffer/expert_23d.npz \
    --out-checkpoint checkpoints/critic_warmup/c23_retrained.pt \
    --device cuda
```

### Bước 04 — Đánh giá Vòng kín trên Tập Bản đồ Kiểm thử Độc lập (`seeds 10000–10019`)
```bash
# Đánh giá mạng nơ-ron thuần (c23 Pure):
python scripts/c23_pipeline/04_evaluate_c23.py \
    --checkpoint checkpoints/critic_warmup/continuous_seed0_refit_warmup_c23.pt \
    --episodes 20 --start-seed 10000 --device cuda \
    --output logs/eval_c23_pure.json

# Đánh giá kết hợp Khiên An toàn Thích nghi (c23 + Safety Shield):
python scripts/c23_pipeline/04_evaluate_c23.py \
    --checkpoint checkpoints/critic_warmup/continuous_seed0_refit_warmup_c23.pt \
    --safety-shield --episodes 20 --start-seed 10000 --device cuda \
    --output logs/eval_c23_shield.json
```

### Bước 05 — Chạy Mô phỏng 3D Trực tiếp hoặc Giao diện Web Gradio
```bash
# Mở cửa sổ mô phỏng 3D trực tiếp trên MetaDrive:
python scripts/c23_pipeline/05_demo_3d_metadrive.py --safety-shield --seed 10000

# Hoặc mở giao diện Web Gradio 4 Tab (Mô phỏng, Thử đầu vào RSSM, Replay CPU, Thống kê):
python scripts/demo_ui.py
```

---

## 4. Kết quả Thực nghiệm Đối chứng trên 20 Bản đồ Kiểm thử (`seeds 10000–10019`)

| Mô hình / Cấu hình | Tỉ lệ về đích (Success) | Hoàn thành lộ trình (Route) | Va chạm xe (Crash) | Văng khỏi đường (Out-of-Road) | Vị trí mã nguồn |
|---|---:|---:|---:|---:|---|
| **Online DreamerV3 (Latent-only)** | 0.0% | 17.5% | 5.0% | 95.0% | `scripts/baselines/train_online_dreamer.py` |
| **Offline BC (Latent-only `[h \| z]`)** | 25.0% | 54.4% | 10.0% | 65.0% | `scripts/baselines/train_bc_ablation.py` |
| **Model-Free Multimodal PPO** | 25.0% | 45.9% | 45.0% | 30.0% | `scripts/baselines/train_ppo.py` |
| **Offline WM + Cầu nối 19D (`c19`)** | 65.0% | 83.2% | 30.0% | 5.0% | `scripts/baselines/` |
| **Đề xuất: `c23` (Thuần mạng nơ-ron)** | **85.0%** | **93.8%** | **15.0%** | **0.0%** | `scripts/c23_pipeline/` |
| **Đề xuất: `c23` + Safety Shield** | **95.0%** | **96.2%** | **5.0%** | **0.0%** | `scripts/c23_pipeline/` + `evaluation/safety_shield.py` |

---

## 5. Kiểm thử Tự động & Tài liệu Tham khảo

Chạy toàn bộ 176 unit tests kiểm tra kiến trúc mạng, luồng gradient, ReplayBuffer, Safety Shield và giao diện Demo (không yêu cầu có sẵn dữ liệu hay checkpoint):

```bash
python -m unittest discover -s tests -v
```

- [Hướng dẫn chi tiết quy trình huấn luyện `c23`, Baselines & Thực nghiệm mở rộng](docs/TRAINING_GUIDE.md)
- [Hướng dẫn sử dụng giao diện Gradio Demo UI](docs/DEMO_UI.md)
- [Tài liệu Khiên an toàn thích nghi & Demo 3D](docs/SAFETY_SHIELD_AND_DEMO_GUIDE.md)
- [Quy chuẩn đánh giá thực nghiệm](docs/EXPERIMENTAL_EVALUATION.md)
- [Đặc tả định dạng dữ liệu & hợp đồng Checkpoint](docs/ARTIFACTS.md)
