# Hướng dẫn Quy trình Huấn luyện, Đánh giá và Đối chứng (AI Pipeline Guide)

Tài liệu này trình bày chi tiết từng bước cài đặt môi trường, huấn luyện mô hình chính **`c23`** theo chuẩn quy trình kỹ thuật AI 5 bước (`scripts/c23_pipeline/`), cũng như cách chạy các mô hình đối chứng (`scripts/baselines/`) và thử nghiệm mở rộng (`scripts/experiments/`).

---

## 1. Cài đặt Môi trường (Python 3.10)

Khuyến nghị sử dụng **Python 3.10**, PyTorch (CPU hoặc CUDA) và MetaDrive 0.4.3.

### Trên Windows (PowerShell)
```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-ui.txt
```

### Kiểm tra toàn bộ 176 Unit Tests trước khi chạy
```powershell
python -m unittest discover -s tests -v
```

> **Lưu ý cho Linux / Google Colab không màn hình (headless):** Có thể cài đặt thư viện OpenGL/EGL khớp driver bằng `python scripts/tools/setup_colab_egl.py --output .tools/nvidia_gl` hoặc bọc lệnh chạy môi trường với `xvfb-run -a`.

---

## 2. Quy trình Chính 5 Bước của Mô hình Đề xuất `c23` (`scripts/c23_pipeline/`)

Mô hình chính **`c23`** tuân theo quy trình học biểu diễn tách biệt gồm 5 bước tuần tự:

```text
[01_collect_data.py] ──► [02_train_world_model.py] ──► [03_train_actor_critic_c23.py] ──► [04_evaluate_c23.py] ──► [05_demo_3d_metadrive.py]
 (bootstrap_23d.npz       (Encoder + RSSM + 4 Heads      (WM đóng băng + Cầu nối c23        (20 bản đồ kiểm thử      (Mô phỏng trực quan 3D
  & expert_23d.npz)        -> wm_23d/latest.pt)           Critic Warmup + Guided Actor)      seeds 10000..10019)      & Gradio Web UI)
```

### Bước 01: Thu thập Dữ liệu Đa phương thức 23 Chiều (`01_collect_data.py`)

Kiểm tra nhanh kích thước quan sát (`image=(64,64,3) uint8`, `state=(23,) float32`, `action=(2,)`):
```bash
python scripts/c23_pipeline/01_collect_data.py --config configs/train.yaml --env-config configs/env_metadrive.yaml --dry-run
```

Thu thập **2 tập dữ liệu riêng biệt** đúng vai trò kỹ thuật:
1. **Tập huấn luyện World Model (`mixed_expert` — 80% chuyên gia + 20% ngẫu nhiên & nhiễu lái):** giúp RSSM và các đầu dự báo `Reward/Continue` nhìn thấy cả quỹ đạo lái chuẩn lẫn các tình huống lệch làn, va chạm:
   ```bash
   python scripts/c23_pipeline/01_collect_data.py \
       --config configs/train.yaml \
       --env-config configs/env_metadrive.yaml \
       --policy mixed_expert \
       --steps 20000 \
       --out data/replay_buffer/bootstrap_23d.npz
   ```
2. **Tập huấn luyện Actor-Critic (`pure_expert` — 100% chuyên gia tất định):** đảm bảo nhãn hành động mẫu không bị nhiễm nhiễu ngẫu nhiên:
   ```bash
   python scripts/c23_pipeline/01_collect_data.py \
       --config configs/train.yaml \
       --env-config configs/env_metadrive.yaml \
       --policy pure_expert \
       --steps 25000 \
       --out data/replay_buffer/expert_23d.npz
   ```

*(Tùy chọn)* Xem trước ảnh `64×64` và vector cảm biến đã thu:
```bash
python scripts/tools/preview_data.py --buffer data/replay_buffer/expert_23d.npz --num-samples 8 --out-dir data/raw_rollouts/preview_23d
```

### Bước 02: Huấn luyện Khối World Model Đa phương thức (`02_train_world_model.py`)

Huấn luyện đồng thời `Dual-Branch Encoder`, `DreamerV3 RSSM` (`h_t` `512-D`, `z_t` `32×32 = 1024-D`), `Image Decoder`, `State Head 23D`, `Reward Head` và `Continue Head` với cơ chế lấy mẫu cân bằng sự kiện tai nạn (`term_ratio = 0.25`) và trọng số phạt bất đối xứng (`negative_reward_weight = 5.0`, `terminal_weight = 15.0`):

```bash
python scripts/c23_pipeline/02_train_world_model.py \
    --config configs/train.yaml \
    --env-config configs/env_metadrive.yaml \
    --wm-config configs/world_model.yaml \
    --buffer data/replay_buffer/bootstrap_23d.npz \
    --ckpt-dir checkpoints/wm_23d \
    --log-dir logs/wm_23d \
    --updates 5000 \
    --batch-size 8 \
    --seq-len 32 \
    --device cuda
```
Kết quả sinh ra checkpoint World Model tại `checkpoints/wm_23d/world_model/latest.pt`.

### Bước 03: Huấn luyện Ngoại tuyến Critic Warm-up & Critic-Guided Actor + Cầu nối `c23` (`03_train_actor_critic_c23.py`)

Đóng băng 100% trọng số World Model, tính thống kê chuẩn hóa Z-score `(μ_c, σ_c)` cho cầu nối `23-D`, sau đó chạy nối tiếp **Pha 3A (1.000 bước Critic Warm-up)** và **Pha 3B (2.000 bước Critic-Guided Actor)**:

```bash
python scripts/c23_pipeline/03_train_actor_critic_c23.py \
    --config configs/c23_offline_ac.yaml \
    --wm-checkpoint checkpoints/wm_23d/world_model/latest.pt \
    --expert-buffer data/replay_buffer/expert_23d.npz \
    --out-checkpoint checkpoints/critic_warmup/c23_retrained.pt \
    --device cuda
```

> **Bảo toàn hiện vật gốc:** Checkpoint chuẩn đang dùng trong báo cáo là `checkpoints/critic_warmup/continuous_seed0_refit_warmup_c23.pt`. Khi chạy huấn luyện lại, luôn đặt tên file mới ở `--out-checkpoint` để đối chứng độc lập.

### Bước 04: Đánh giá Vòng kín trên Tập Bản đồ Kiểm thử (`04_evaluate_c23.py`)

Đánh giá trên 20 bản đồ hold-out chưa từng xuất hiện trong tập huấn luyện (`seeds 10000–10019`, trong khi tập train dùng `seeds 0–99`):

```bash
# 4a. Bản c23 thuần mạng nơ-ron (không bật Safety Shield ngoài):
python scripts/c23_pipeline/04_evaluate_c23.py \
    --checkpoint checkpoints/critic_warmup/continuous_seed0_refit_warmup_c23.pt \
    --episodes 20 --start-seed 10000 --device cuda \
    --output logs/eval_c23_pure.json

# 4b. Bản c23 kết hợp Khiên an toàn thích nghi (Adaptive Safety Shield):
python scripts/c23_pipeline/04_evaluate_c23.py \
    --checkpoint checkpoints/critic_warmup/continuous_seed0_refit_warmup_c23.pt \
    --safety-shield --episodes 20 --start-seed 10000 --device cuda \
    --output logs/eval_c23_shield.json
```

### Bước 05: Trực quan hóa Mô phỏng 3D & Giao diện Gradio (`05_demo_3d_metadrive.py` & `demo_ui.py`)

```bash
# Chạy xe trực tiếp trên cửa sổ 3D MetaDrive:
python scripts/c23_pipeline/05_demo_3d_metadrive.py --safety-shield --seed 10000

# Mở giao diện Web Gradio 4 Tab:
python scripts/demo_ui.py
```

---

## 3. Các Mô hình Đối chứng & Nghiên cứu Loại bỏ Thành phần (`scripts/baselines/`)

Các script đối chứng dùng cho mục **Ablation Study & Baseline Comparison (Chương 4.3)** được đặt riêng trong `scripts/baselines/`:

1. **Đối chứng Model-Free Multimodal PPO (`train_ppo.py`):**
   Huấn luyện trực tiếp từ cùng đầu vào ảnh `64×64×3` + `23-D` state không qua World Model (`204.800` bước môi trường):
   ```bash
   python scripts/baselines/train_ppo.py --config configs/baselines/ppo.yaml --device cuda
   ```
2. **Đối chứng Online DreamerV3 Latent Imagination (`train_online_dreamer.py`):**
   Huấn luyện trực tuyến qua tưởng tượng chuỗi ẩn `imagine_rollout` (minh họa hiện tượng sai số mô hình tích lũy):
   ```bash
   python scripts/baselines/train_online_dreamer.py --config configs/train.yaml --device cuda --ckpt-dir checkpoints/exp_online
   ```
3. **Ablation `Latent-only` (không có cầu nối `c`, Actor chỉ nhận `[h_t || z_t]` `1536-D`):**
   ```bash
   python scripts/baselines/train_bc_ablation.py \
       --config configs/experiments/train_pilot.yaml \
       --expert-buffer data/replay_buffer/expert_19d.npz \
       --wm-checkpoint checkpoints/retrain_v2/world_model/latest.pt \
       --out-dir checkpoints/bc_latent_only_repro \
       --updates 2000 --batch-size 8 --device cuda
   ```
   *(Nếu thêm cờ `--control-state --control-state-source observed` trên dữ liệu 19 chiều và kết hợp `pretrain_critic_offline.py`, ta thu được bản Ablation cầu nối 19 chiều **`c19`**).*

---

## 4. Các Thử nghiệm Mở rộng Sau Bản Chính `c23` (`scripts/experiments/`)

1. **Tinh chỉnh theo chương trình cho giao thông dày (`scripts/experiments/dense_traffic/`):**
   - `collect_hard_curriculum.py`: Thu thập dữ liệu hỗn hợp mật độ cao (`0.20–0.30`) và kịch bản sự cố (`accident_prob = 0.20`).
   - `finetune_c23_curriculum.py`: Đóng băng World Model 23D, tinh chỉnh ấm Actor-Critic từ `c23.pt` kèm neo trọng số L2 (`c23_hard.pt`).
2. **Thử nghiệm bộ dò cảnh báo phanh tuyến tính (`scripts/experiments/brake_probe/`):**
   - `collect_brake_replay.py`, `train_brake_probe.py`, `eval_brake_probe.py`, `refit_c23_throttle.py`: Huấn luyện bộ phân loại Logistic/PCA dự báo phanh khẩn cấp trên không gian ẩn đóng băng của `c23`.
3. **Lưu trữ kiểm định lịch sử 19D (`scripts/experiments/legacy_p1_p4/`):**
   - Các script đánh giá sai số tưởng tượng nhiều bước P1–P4 giai đoạn đầu nghiên cứu (tài liệu lưu tại `docs/archive/`).
