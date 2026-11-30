# Hướng dẫn huấn luyện CNN từ bộ dữ liệu HAR

## 1. Dữ liệu đã bàn giao

Ảnh ở `dataset/train/<label>/`, `dataset/val/<label>/`, `dataset/test/<label>/`. Ba nhãn đã chốt: `standing`, `sitting`, `moving`. Manifest ở `metadata/dataset_split_manifest.csv` ghi đường dẫn tương đối `output_path`; có thể đọc theo manifest hoặc theo thư mục, nhưng phải giữ đúng split. Train 360 ảnh, val 45, test 45; mỗi lớp 120/15/15. Không chia lại tập hoặc đổi nhãn.

Ánh xạ class index đề xuất và cần **lưu cố định cùng checkpoint**:

| Index | Lớp |
|---:|---|
| 0 | standing |
| 1 | sitting |
| 2 | moving |

Đừng dựa vào thứ tự thư mục do thư viện tự suy ra nếu chưa kiểm tra. Đây là bộ **3 lớp**; không tự biến `moving` thành `walking` và `running`.

## 2. Ảnh trên đĩa và tensor đầu vào

Toàn bộ 450 file trên đĩa là JPEG. Có 449 ảnh RGB và 1 ảnh grayscale; kích thước ảnh không đồng nhất. Chúng **không phải** tensor đã resize/normalize. Khi DataLoader đọc một ảnh, cần chỉnh hướng EXIF, chuyển RGB, rồi áp dụng đúng pipeline đã chọn.

Pipeline tham chiếu tại `src.data.preprocessing.preprocess_image(path, normalize=True)`: giữ tỷ lệ khi thu nhỏ, padding đen để được **HWC (224, 224, 3)**, `float32`, pixel [0,1]. Khi đưa vào PyTorch CNN, chuyển HWC sang **CHW (3, 224, 224)**. Kiểm tra batch shape, dtype và miền giá trị trước khi huấn luyện. Hàm trả NumPy array; nó chưa tự tạo tensor hoặc batch.

Nếu dùng hàm với `normalize=True`, **không chia tiếp cho 255** hoặc áp dụng `ToTensor` có chia 255 lần nữa. Nếu chọn transform khác, chỉ chuẩn hóa [0,1] một lần. Preprocessing khi inference phải khớp pipeline dùng lúc training.

## 3. Mô hình pretrained

Trọng số pretrained có thể yêu cầu resize/crop và chuẩn hóa mean/std riêng. Đọc transform đi kèm đúng bộ trọng số rồi chọn một pipeline nhất quán. Có thể đọc JPEG gốc bằng PIL, chỉnh EXIF và chuyển RGB, sau đó dùng transform của trọng số; **đừng đưa ảnh đã qua pipeline 224×224 và [0,1] vào một transform lại giả định ảnh gốc 0–255**. Nếu kết hợp padding tham chiếu với mean/std pretrained, kiểm tra rõ thứ tự và miền giá trị. ResNet trong `src.validation.resnet_review` chỉ dùng kiểm tương đồng dữ liệu, không phải mô hình HAR được bàn giao.

## 4. Quy trình train đề xuất

1. Chạy `python -m src.validation.quality_checks final` từ thư mục gốc; xem từng dòng PASSED. Script này chưa đảm bảo exit code khác 0 cho mọi lỗi.
2. Tạo DataLoader theo ba split đã chốt và ánh xạ nhãn cố định. Kiểm tra vài batch, đặc biệt ảnh grayscale được chuyển RGB.
3. Áp dụng augmentation **chỉ trên train**. Val và test dùng biến đổi xác định, không ngẫu nhiên.
4. Chọn kiến trúc, loss và hyperparameter; huấn luyện trên train, dùng val để chọn checkpoint và điều chỉnh.
5. Chỉ sau khi chốt mô hình, đánh giá **một lần trên test**; không dùng test để tuning.
6. Báo cáo accuracy, precision, recall, F1-score theo từng lớp và trung bình, cùng confusion matrix. Nêu rõ cách tính trung bình và class order.
7. Lưu checkpoint, class-index mapping, cấu hình preprocessing, seed huấn luyện và phiên bản thư viện để inference có thể tái lập.

Không cần chạy lại `organize_dataset`, `split_dataset` hoặc tải dữ liệu ứng viên. Chúng không có đầy đủ đầu vào trong gói bàn giao tối thiểu.

## 5. Kết quả kiểm tra và giới hạn

Đã kiểm: 450 ảnh đọc được; manifest khớp; 450 SHA-256 duy nhất; không có exact duplicate giữa split; 450/450 ảnh qua preprocessing; báo cáo pHash không có cặp nghi vấn giữa split ở ngưỡng 8. Báo cáo ResNet giữ 30 cặp tương đồng cao để xem xét. Kiểm nguồn chỉ xác định được 63/450 ảnh; 387 ảnh còn `UNKNOWN`. Không có kiểm chứng đầy đủ về người, video, phiên chụp hoặc giấy phép của mọi ảnh. Tập val/test nhỏ, mỗi lớp chỉ 15 ảnh, nên diễn giải chỉ số thận trọng.

Notebook EDA và hình ở `notebooks/`, `metadata/eda_figures/`. Hướng dẫn lệnh và chức năng script nằm trong `src/README.md`. Không có mã training hoặc mô hình đã huấn luyện trong bản bàn giao.
