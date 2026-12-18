# Cách đọc các sơ đồ và kết quả c23

Hai sơ đồ dưới đây mô tả cấu hình mặc định của [bước 03](../../scripts/c23_pipeline/03_train_actor_critic_c23.py) và [bước 04](../../scripts/c23_pipeline/04_evaluate_c23.py). Mã `8f9e380` cũng dùng các giá trị này khi chạy mặc định. Các tên tệp dùng cho lệnh huấn luyện mới được ghi ở [hướng dẫn](../TRAINING_GUIDE.md).

## Phân luồng dữ liệu

```mermaid
flowchart LR
  M["MetaDrive · RGB và 23 số đo"] --> X["mixed_expert · 20.000 bước"]
  M --> E["pure_expert · lệnh chuyên gia xác định"]
  X --> W["02 · Học mô hình thế giới"]
  W --> H["03 · Cố định mô hình, trích h và z"]
  E --> H
  E --> R["Phần thưởng và cờ dừng"]
  R --> C["3A · Học Critic"]
  H --> C
  H --> A["3B · Học Actor"]
  C -->|Trọng số sai số| A
  E -->|Lệnh mẫu| A
  N["Nhánh riêng · RGB và 19 số đo"] --> O["Hành trình lệch lệnh BC"]
  O --> P["Học lại và đánh giá dự báo 1, 5, 15 bước"]
```

Tại mỗi bước của `mixed_expert`, xác suất chọn chuyên gia kèm nhiễu lái là 0,8. Nhánh còn lại lấy lệnh ngẫu nhiên. Trong dữ liệu `pure_expert`, hai pha dùng chung chuỗi hành trình chuyên gia. Nhóm kiểm tra nguồn và mã băm của dữ liệu. Hồ sơ BC ban đầu ghi 6.000 bước. Tệp 25.000 bước là bộ riêng trong ví dụ huấn luyện lại.

## Đường truyền tới Actor và Critic

```mermaid
flowchart TD
  I["Ảnh và 23 số đo"] --> E["Encoder · 256 + 256"]
  E --> H["RSSM · h 512 và z 1024"]
  F["Lệnh đã thực thi ở bước trước"] --> H
  I --> Z["Chuẩn hóa riêng 23 số đo"]
  Z --> K["Chỉ Actor chặn chỉ số 19–22 trong khoảng ±2,5"]
  Z --> C["Critic · 1559 đầu vào"]
  H --> C
  H --> A["Mạng Actor · 1559 đầu vào"]
  K --> A
  C --> V["Giá trị dùng khi học"]
  A --> B["Ba quy tắc trong Actor khi đánh giá c23"]
  B -->|Tắt hỗ trợ ngoài| L["Lệnh thực thi"]
  B -->|Bật hỗ trợ ngoài| S["Safety Shield"]
  S --> L
```

Theo [mã học bắt chước](../../training/imitation.py), với mục tiêu `yᵢ = symlog(Gᵢ)` và dự đoán giá trị `Vᵢ`, cấu hình mặc định áp dụng

```text
γ = 0,997      β = 2
dᵢ = clip(yᵢ − Vᵢ, −4, 4)
uᵢ = clip(exp(dᵢ / β), 0.5, 2.5)
wᵢ = uᵢ / mean(u)
L = mean(wᵢ × (a_mạng − a_chuyên_gia)²)
```

Trung bình của `u` lấy trên các bước còn lại sau khi bỏ phần đầu đoạn. Cùng một trọng số dùng cho cả hai kênh và được giữ cố định khi lấy đạo hàm. `critic_weight_mean` ghi trung bình của `u` trước chuẩn hóa. Khi hết giờ, đường tính tổng thưởng của phiên bản đã kiểm dùng `done` trong khi nhãn Continue dùng `terminated`.

## Hình lưu từ các lần thử trước

Bốn PNG dưới đây được giữ nguyên để truy vết. Dùng sơ đồ trên và [bảng tính từ JSON](../../README.md) khi trích kết quả hiện hành.

| Tệp lịch sử | Giới hạn và đính chính |
|---|---|
| [arch_0](arch_0_overall_system.png) | Nhánh chuẩn hóa rẽ trước phép chặn riêng của Actor. Ba quy tắc nội bộ đứng trước Shield. |
| [arch_3](arch_3_actor_critic_c23.png) | Dùng γ = 0,997, hai phép chặn và phép chuẩn hóa như trên. |
| [chart2](chart2_ac_data.png) | Phần c có thưởng mỗi bước 0,572092 trên bộ hỗn hợp và 0,757565 trên bộ chuyên gia 25.000 bước. Tính trước khi làm tròn được +32,42%, tức +32,4% khi giữ một chữ số thập phân. Đây là so sánh dữ liệu thu thập. |
| [chart6](chart6_all_models_comparison.png) | Nhiều thành phần thay đổi giữa các hàng. Không quy mức tăng cho riêng một nâng cấp. Chỉ đối chiếu bốn cấu hình có dữ liệu từng lượt ở cùng giới hạn 1.400 bước. |
