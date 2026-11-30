# HAR CNN — bộ dữ liệu bàn giao cho huấn luyện

## Mục tiêu

Dự án chuẩn bị bộ ảnh Human Activity Recognition (HAR) để thành viên tiếp theo huấn luyện và đánh giá mô hình CNN. Phần Data Engineer đã hoàn thành tạo dữ liệu, chia tập, EDA, tiền xử lý tham chiếu và kiểm tra chất lượng. Dự án **chưa có mã huấn luyện hoặc mô hình đã huấn luyện**.

Bộ dữ liệu đã chốt có **3 lớp**: `standing` (đứng), `sitting` (ngồi), `moving` (di chuyển). `moving` không được tự tách thành walking/running.

## Cấu trúc bàn giao

```text
dataset/{train,val,test}/{standing,sitting,moving}/  ảnh JPEG dùng cho training
metadata/                                        manifest, EDA, báo cáo chất lượng
notebooks/dataset_analysis.ipynb                 notebook EDA
src/data/                                        dựng dữ liệu và preprocessing
src/validation/                                  kiểm tra chất lượng
src/README.md                                    lệnh và chức năng từng script
TRAINING_GUIDE.md                                hướng dẫn riêng cho người train
requirements.txt                                 snapshot dependency đã kiểm thử
```

`dataset_final/`, `dataset_candidates/`, `dataset_raw/` và COCO annotations thuộc quá trình chuẩn bị dữ liệu tại dự án gốc; **không nằm trong gói bàn giao tối thiểu**. Vì thế các bước dựng lại dataset và một số kiểm tra ứng viên cần dữ liệu gốc mới chạy được.

## Dataset và nguồn dữ liệu

| Lớp | Train | Val | Test | Tổng |
|---|---:|---:|---:|---:|
| standing | 120 | 15 | 15 | 150 |
| sitting | 120 | 15 | 15 | 150 |
| moving | 120 | 15 | 15 | 150 |
| **Tổng** | **360** | **45** | **45** | **450** |

Tỷ lệ là 80/10/10; seed khi chia là 42. `metadata/dataset_split_manifest.csv` lưu `file_name`, `label`, `split`, `source_path`, `output_path`. Trong gói bàn giao, `output_path` là đường dẫn tương đối đến ảnh. Các ảnh lưu trên đĩa là JPEG: 449 ảnh ở chế độ RGB và 1 ảnh ở chế độ grayscale. DataLoader cần chuyển tất cả sang RGB.

Nguồn gốc được ghi trong `metadata/source_audit.csv`: 63/450 ảnh có nguồn `KNOWN`, 387/450 ảnh `UNKNOWN`. Vì vậy **chưa thể xác minh đầy đủ nguồn của từng ảnh**. Các kiểm tra trùng ảnh không chứng minh độc lập theo người, video hoặc phiên chụp.

## Tiền xử lý

Hàm `src.data.preprocessing.preprocess_image(path, normalize=True)` đọc ảnh, chỉnh hướng EXIF, chuyển RGB, thu nhỏ giữ tỷ lệ, padding nền đen vào canvas 224×224, rồi trả mảng HWC `float32` trong [0,1]. Ảnh JPEG trong `dataset/` **chưa được lưu sẵn ở dạng tensor 224×224 đã chuẩn hóa**. DataLoader hoặc pipeline inference phải áp dụng preprocessing tương ứng lúc đọc. Xem [TRAINING_GUIDE.md](TRAINING_GUIDE.md) để tránh chuẩn hóa hai lần và xử lý mô hình pretrained.

## EDA và kiểm tra chất lượng

`notebooks/dataset_analysis.ipynb` và `metadata/eda_figures/` lưu phân bố lớp/split, kích thước, tỷ lệ khung hình và ảnh mẫu. Theo `metadata/eda_summary.csv`, kích thước trung bình là 514,08×489,54; 245 ảnh ngang, 184 ảnh dọc và 21 ảnh gần vuông.

Kiểm tra trên dữ liệu hiện tại: 450/450 ảnh đọc được; 450 SHA-256 duy nhất; không có exact duplicate giữa split; manifest khớp 450 ảnh; 450/450 ảnh qua preprocessing; báo cáo pHash `near_duplicate_leakage.csv` không có dòng nghi vấn ở ngưỡng 8. ResNet50 được dùng **để rà soát tương đồng**, không phải mô hình HAR đã huấn luyện; `resnet_similarity_report.csv` chứa 30 cặp có similarity cao để xem thủ công. Không suy ra rằng mọi dạng leakage đã được loại trừ.

## 8 script chức năng

| Script | Công dụng |
|---|---|
| `src/data/preprocessing.py` | Hàm xử lý ảnh, kiểm mẫu, kiểm toàn bộ và trực quan hóa |
| `src/data/organize_dataset.py` | Dựng `dataset_final/` từ nhãn/ứng viên ở dự án gốc |
| `src/data/split_dataset.py` | Tạo `dataset/` và manifest từ `dataset_final/` |
| `src/validation/quality_checks.py` | Validation cuối, integrity, exact duplicate và cross-split SHA-256 |
| `src/validation/check_near_duplicates.py` | pHash ứng viên hoặc giữa các split |
| `src/validation/analyze_image_sizes.py` | Thống kê kích thước trên `dataset_final/` |
| `src/validation/audit_image_sources.py` | Ghép thông tin nguồn ảnh từ metadata |
| `src/validation/resnet_review.py` | Trích đặc trưng ResNet, so similarity và tạo ảnh review |

Một số lệnh Data Engineer cần `dataset_final/` hoặc ảnh ứng viên nên không chạy được trong gói bàn giao tối thiểu. Người train chỉ cần `dataset/`, manifest, preprocessing và validation cuối.

## Môi trường và lệnh chính

Đã kiểm thử trên **Python 3.14.8** với các phiên bản ghim trong `requirements.txt`, gồm NumPy 2.5.4, PyTorch 2.14.1+cpu và torchvision 0.29.1+cpu. File requirements là snapshot đầy đủ 142 gói của môi trường làm việc, gồm cả công cụ EDA/Jupyter; không phải danh sách dependency tối thiểu. `pip install --dry-run --no-deps -r requirements.txt` và `pip check` đạt trong môi trường hiện tại. Chưa kiểm chứng cài đặt lại từ đầu trên máy khác.

Từ thư mục gốc:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m src.validation.quality_checks final
```

`quality_checks final` chỉ đọc và in các trạng thái kiểm tra. Khi chạy các lệnh tạo CSV khác, dùng bản sao hoặc thư mục tạm để tránh ghi đè báo cáo gốc. Xem `src/README.md` cho các lệnh bổ sung.

## Bước tiếp theo cho người train

Đọc [TRAINING_GUIDE.md](TRAINING_GUIDE.md); cố định ánh xạ nhãn, xây DataLoader với preprocessing nhất quán, augmentation chỉ cho train, chọn kiến trúc và huấn luyện CNN. Dùng val để chọn mô hình; giữ test cho đánh giá cuối. Báo cáo accuracy, precision, recall, F1-score và confusion matrix. Không chạy lại bước dựng/chia dataset đã chốt.
