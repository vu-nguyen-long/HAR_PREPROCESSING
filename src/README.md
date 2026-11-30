# HAR CNN: mã trong `src`

Dataset hiện hữu có **3 lớp** `standing`, `sitting`, `moving`: 450 ảnh, mỗi lớp 120 train / 15 val / 15 test. Định hướng tương lai gồm `standing`, `sitting`, `walking`, `running`, nhưng **mã và dữ liệu hiện tại chưa hỗ trợ 4 lớp**. Không tự tách nhãn `moving`.

Chạy lệnh từ thư mục gốc dự án. Những script tạo báo cáo ghi vào `metadata/`; để kiểm thử mà không đổi metadata, dùng bản sao dự án hoặc `quality_checks exact-leakage --output-dir <thư_mục_tạm>`.

## Người phụ trách training AI

1. Dùng `dataset/train` để huấn luyện, `dataset/val` để chọn mô hình và `dataset/test` để đánh giá cuối. Đọc `metadata/dataset_split_manifest.csv` và cố định thứ tự class.
2. Dùng `src.data.preprocessing.preprocess_image(path, normalize=True)` cho ảnh đầu vào. Kết quả là RGB 224×224, `float32`, giá trị [0,1].
3. Trước khi train, chạy `python -m src.validation.quality_checks final` để kiểm số lượng, ảnh hỏng, SHA-256, manifest và preprocessing. Script hiện in trạng thái từng mục; exit code chưa phản ánh mọi loại lỗi.
4. Không chạy lại bước tạo hoặc chia dataset hiện có.

## 8 script chức năng

| Script | Chức năng, đầu vào → đầu ra |
|---|---|
| `data/preprocessing.py` | Tiền xử lý ảnh; `python -m src.data.preprocessing smoke` kiểm mẫu, `validate` kiểm 450 ảnh và ghi `metadata/preprocessing_report.csv`, `visualize` so ảnh trước/sau |
| `data/organize_dataset.py` | Nhãn + ảnh ứng viên/raw → `dataset_final/`; chỉ dùng khi dựng lại dữ liệu |
| `data/split_dataset.py` | `dataset_final/` → `dataset/` và manifest; seed 42, 120/15/15 mỗi lớp; từ chối ghi đè đầu ra đã tồn tại |
| `validation/quality_checks.py` | `final` kiểm dataset cuối; `integrity` kiểm ảnh ứng viên thiếu/hỏng/trùng tên; `exact-candidates` kiểm SHA-256 ứng viên; `exact-leakage` kiểm SHA-256 giữa split |
| `validation/check_near_duplicates.py` | `candidates` tạo `metadata/near_duplicates.csv`; `splits` tạo `metadata/near_duplicate_leakage.csv`; pHash ngưỡng 8 |
| `validation/analyze_image_sizes.py` | `dataset_final/` → `metadata/image_statistics.csv` |
| `validation/audit_image_sources.py` | Manifest + CSV metadata → `metadata/source_audit.csv` |
| `validation/resnet_review.py` | `features`: dataset → `resnet_features.npz`; `similarity`: NPZ → `resnet_similarity_report.csv`; `visualize`: CSV → ảnh trong `metadata/leakage_review/` |

Ví dụ lệnh: `python -m src.validation.quality_checks integrity`, `python -m src.validation.check_near_duplicates splits`, `python -m src.validation.resnet_review features`. Với ResNet, chạy theo thứ tự `features` → `similarity` → `visualize`.

Các script thu thập và gán nhãn cũ không còn trong `src`; bản gốc có trong `HAR_CNN_EXTRA_SCRIPTS_BACKUP/` và commit Git `05e1be5`. README ở gốc dự án vẫn có một số đường dẫn cũ vì phạm vi sửa lần này chỉ gồm `src` và `.venv`.
