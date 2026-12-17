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

### Kiểm tra toàn bộ Unit Tests trước khi chạy
```powershell
python -m unittest discover -s tests -v
```

> **Lưu ý cho Linux / Google Colab không màn hình (headless):** Có thể cài đặt thư viện OpenGL/EGL khớp driver bằng `python scripts/tools/setup_colab_egl.py --output .tools/nvidia_gl` hoặc bọc lệnh chạy môi trường với `xvfb-run -a`.

---

## 2. Quy trình Chính 5 Bước của Mô hình Đề xuất `c23` (`scripts/c23_pipeline/`)

Bước 01 tạo hai bộ dữ liệu. Tệp hỗn hợp đi tới bước 02, tệp chuyên gia xác định đi tới bước 03. Bước 03 giữ cố định mô hình thế giới đã học ở bước 02. Bước 04 và 05 phải trỏ đến cùng tệp đầu ra nếu muốn so sánh hành vi. Xem [sơ đồ và công thức](figures/README.md).

### Bước 01: Thu thập Dữ liệu Đa phương thức 23 Chiều (`01_collect_data.py`)

Kiểm tra nhanh kích thước quan sát (`image=(64,64,3) uint8`, `state=(23,) float32`, `action=(2,)`):
```bash
python scripts/c23_pipeline/01_collect_data.py --config configs/train.yaml --env-config configs/env_metadrive.yaml --dry-run
```

Tạo các tệp trong thư mục riêng nếu đã có dữ liệu từ lần chạy trước.

1. **Dữ liệu cho mô hình thế giới.** Mỗi bước, `mixed_expert` chọn chuyên gia với xác suất 0,8, gọi ở chế độ ngẫu nhiên, thêm nhiễu chuẩn σ = 0,10 vào kênh lái rồi chặn hai kênh. Các bước còn lại và trường hợp gọi chuyên gia bị lỗi dùng lệnh ngẫu nhiên. Xác suất chọn nhánh không cho biết tỉ lệ quan sát thực tế.
   ```bash
   python scripts/c23_pipeline/01_collect_data.py \
       --config configs/train.yaml \
       --env-config configs/env_metadrive.yaml \
       --policy mixed_expert \
       --steps 20000 \
       --out data/replay_buffer/bootstrap_23d.npz
   ```
2. **Dữ liệu cho Critic và Actor.** `pure_expert` gọi chuyên gia ở chế độ xác định, không thêm nhiễu. Bộ đệm lưu hai kênh lệnh thực thi sau khi giới hạn và tệp mô tả kèm mã băm.
   ```bash
   python scripts/c23_pipeline/01_collect_data.py \
       --config configs/train.yaml \
       --env-config configs/env_metadrive.yaml \
       --policy pure_expert \
       --steps 25000 \
       --out data/replay_buffer/expert_23d_25k.npz
   ```

*(Tùy chọn)* Xem trước ảnh `64×64` và vector cảm biến đã thu:
```bash
python scripts/tools/preview_data.py --buffer data/replay_buffer/expert_23d_25k.npz --num-samples 8 --out-dir data/raw_rollouts/preview_23d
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
    --expert-buffer data/replay_buffer/expert_23d_25k.npz \
    --out-checkpoint checkpoints/critic_warmup/c23_retrained.pt \
    --device cuda
```

`expert_23d_25k.npz` là tệp mẫu cho lần chạy mới. Hồ sơ bắt chước ban đầu của hai bản lưu c23 ghi 6.000 bước. Chỉ tên `continuous_seed0_refit_warmup_c23.pt` chưa phân biệt được hai bản. Xem [mã nhận dạng và giới hạn đối chiếu](ARTIFACTS.md).

Cấu hình `buffer.term_ratio` điều khiển phần lấy mẫu ưu tiên có `done` trong cả hai pha. Phần còn lại vẫn rút từ toàn bộ cửa sổ, vì vậy tỉ lệ quan sát có thể cao hơn. Pha 3A luôn chọn trạng thái xác định. Ở pha 3B, `stage3_training.posterior_mode` nhận `alternating` (bước lẻ xác định, bước chẵn lấy mẫu), `deterministic` hoặc `stochastic`. Đặt `critic_guided: false` để học bắt chước không trọng số ở pha 3B. Dùng thư mục log và tệp đầu ra riêng cho từng lần chạy. Cấu hình hiệu lực nằm trong `run_config.json` và `imitation.run_config` của checkpoint.

### Bước 04: Đánh giá Vòng kín trên Tập Bản đồ Kiểm thử (`04_evaluate_c23.py`)

Mỗi lệnh dùng cùng bộ trọng số, mã bản đồ và trần 1.400 bước. `pure` chỉ tắt Shield ngoài. Lệnh từ mạng vẫn qua ba quy tắc khi đánh giá c23. Nếu bỏ `--horizon`, cấu hình môi trường từ checkpoint có thể dùng trần khác.

```bash
# 4a. c23 tắt Safety Shield ngoài.
python scripts/c23_pipeline/04_evaluate_c23.py \
    --checkpoint checkpoints/critic_warmup/c23_retrained.pt \
    --episodes 20 --start-seed 10000 --horizon 1400 --device cuda \
    --output logs/eval_c23_pure.json

# 4b. Bản c23 kết hợp Khiên an toàn thích nghi (Adaptive Safety Shield):
python scripts/c23_pipeline/04_evaluate_c23.py \
    --checkpoint checkpoints/critic_warmup/c23_retrained.pt \
    --safety-shield --episodes 20 --start-seed 10000 --horizon 1400 --device cuda \
    --output logs/eval_c23_shield.json
```

### Bước 05: Trực quan hóa Mô phỏng 3D & Giao diện Gradio (`05_demo_3d_metadrive.py` & `demo_ui.py`)

```bash
# Chạy xe trực tiếp trên cửa sổ 3D MetaDrive:
python scripts/c23_pipeline/05_demo_3d_metadrive.py --checkpoint checkpoints/critic_warmup/c23_retrained.pt --safety-shield --seed 10000 --horizon 1400

# Mở giao diện Web Gradio:
python scripts/demo_ui.py
```

---

## 3. Các Mô hình Đối chứng & Nghiên cứu Loại bỏ Thành phần (`scripts/baselines/`)

Các script đối chứng dùng cho mục **đối chứng và tách thành phần (Chương 3)** được đặt riêng trong `scripts/baselines/`:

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
