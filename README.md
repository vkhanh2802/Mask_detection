# Phát hiện đeo khẩu trang trong ảnh

Object detection hai lớp (`with_mask`, `without_mask`) bằng Ultralytics YOLO26n, kèm ứng dụng Gradio để tải ảnh lên và xem kết quả.

![Demo](assets/demo.jpg)

## Kết quả trên tập test (128 ảnh)

| Lớp | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| with_mask | 0.948 | 0.876 | 0.948 | 0.657 |
| without_mask | 0.922 | 0.811 | 0.887 | 0.589 |
| **all** | **0.935** | **0.844** | **0.918** | **0.623** |

Huấn luyện 50 epoch với ảnh 640 trên 597 ảnh train, mất khoảng 15 phút trên RTX 3050 6GB.

### Dự đoán trên ảnh test

![Dự đoán trên 8 ảnh test](assets/predictions.jpg)

### Confusion matrix (ngưỡng tin cậy 0.25)

![Confusion matrix](assets/confusion_matrix.png)

### Quá trình huấn luyện

![Đường cong loss và metric](assets/training_curves.png)

## Cài đặt (Windows, GPU NVIDIA)

```powershell
conda create -p .venv python=3.12 -y
```

```powershell
.\.venv\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

```powershell
.\.venv\python.exe -m pip install -r requirements.txt
```

## Dữ liệu

Tải `MaskFaceDataset.zip` từ [Google Drive của môn học](https://drive.google.com/file/d/1nng7lMDXqTT4Hrmje0BCSf5nq-9jc3QF/view?usp=sharing) (cần đăng nhập Google), giải nén để có `data/raw/images/` và `data/raw/annotations/`.

## Chạy từng bước

Chuyển nhãn sang định dạng YOLO, bỏ lớp đeo sai, chia train/val/test:

```powershell
.\.venv\python.exe -m src.prepare_data --drop mask_weared_incorrect
```

Thống kê dữ liệu:

```powershell
.\.venv\python.exe -m src.eda
```

Huấn luyện (khoảng 15 phút trên RTX 3050 6GB; nếu hết VRAM thì thêm `--batch 8`):

```powershell
.\.venv\python.exe -m src.train
```

Mỗi lần train lại, Ultralytics tạo thư mục mới (`runs/yolo26n-2`, ...). Khi đó thêm `--weights runs/yolo26n-2/weights/best.pt` vào các lệnh bên dưới.

Đánh giá trên tập test:

```powershell
.\.venv\python.exe -m src.evaluate
```

Dự đoán trên ảnh mới (một file hoặc cả thư mục):

```powershell
.\.venv\python.exe -m src.predict --source data/new_images
```

Phân tích lỗi:

```powershell
.\.venv\python.exe -m src.analyze_errors
```

Mở ứng dụng demo tại http://localhost:7860:

```powershell
.\.venv\python.exe app/app.py
```

Chạy test:

```powershell
.\.venv\python.exe -m pytest
```

## Cấu trúc

```
src/        chuẩn bị dữ liệu, EDA, train, đánh giá, dự đoán, phân tích lỗi
app/        ứng dụng Gradio
tests/      unit test
assets/     ảnh kết quả dùng trong README
data/, runs/ không đưa lên git (kể cả file trọng số *.pt)
```
