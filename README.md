# Dự án Dự đoán Rủi ro Tín dụng (Credit Risk Scoring) - VietFin

Dự án này là bài tập **Assignment 2: Empirical project in Python** thuộc môn **ECON1612 - Big Data, Machine Learning, and Society** (tình huống **S3-2025**). Mục tiêu là xây dựng mô hình học máy có trách nhiệm để dự đoán khả năng vỡ nợ trong vòng 90 ngày (`default_within_90d`) cho nền tảng cho vay vi mô số giả định **VietFin** tại Việt Nam.

## 1. Mục tiêu Dự án
* Dự đoán xác suất khách hàng vỡ nợ trong 90 ngày để giảm thiểu tổn thất tín dụng.
* Khoanh vùng các hồ sơ rủi ro cao cần thẩm định thủ công.
* Đảm bảo mô hình có tính công bằng (fairness) và dễ giải thích (interpretability).

## 2. Cấu trúc Dữ liệu
* **Nguồn dữ liệu:** `fintech_microloan_default_s3_2025(in).csv` (tổng cộng 12.000 dòng, 35 cột).
* **Quy tắc lọc dữ liệu:** Dựa trên mã sinh viên **`S3914529`** (chữ số cuối là `9` — số lẻ), notebook sử dụng tập dữ liệu con gồm 6.000 dòng đầu tiên (`iloc[0:6000]`).
* **Biến mục tiêu (`default_within_90d`):**
  * Lớp `0` (Không vỡ nợ): 5.348 hồ sơ (89,13%)
  * Lớp `1` (Vỡ nợ): 652 hồ sơ (10,87%)
  * **Tỷ lệ mất cân bằng:** $8.20:1$

## 3. Chất lượng Dữ liệu & Tiền xử lý
Các vấn đề chất lượng dữ liệu đã được phát hiện trong quá trình kiểm tra (Bước 3):

* **Giá trị thiếu (Missing Values):**
  * `income_verification`: 1.996 dòng (33,27%)
  * `mobile_data_usage_gb`: 460 dòng (7,67%)
  * `education_level`: 336 dòng (5,60%)
  * `monthly_income_vnd`, `debt_to_income_ratio`, `loan_to_income_ratio`: mỗi cột thiếu 245 dòng (4,08%)
  * `avg_transaction_value_vnd`: 165 dòng (2,75%)
* **Giá trị ngoại lai mã hóa (`999`):**
  * `past_due_days_12m`: 10 dòng (0,17%), khoảng hợp lệ $[0, 88]$
  * `transaction_count_30d`: 6 dòng (0,10%), khoảng hợp lệ $[8, 54]$
* **Chuẩn hóa kiểu dữ liệu:**
  * Chuyển đổi giá trị `'55+'` ở cột `age` sang `'56'` (`int64`).
  * Định dạng lại `application_date` theo chuẩn `%d/%m/%Y` (`datetime64[ns]`).
  * Kiểm tra trùng lặp: không có bản ghi trùng lặp (giữ nguyên 6.000 dòng).

## 4. Phân tích Khám phá Dữ liệu (EDA)
Các chỉ số KPI chính trên tập dữ liệu 6.000 khoản vay:
* **Tỷ lệ vỡ nợ tổng thể:** 10,87%
* **Giá trị khoản vay:** Trung bình 7.106.184 VND | Trung vị 5.622.500 VND
* **Tổng giá trị danh mục:** 42.637.101.000 VND
* **Tỷ lệ nợ trên thu nhập (`debt_to_income_ratio`):** Trung bình 0,20 | Trung vị 0,13
* **Lịch sử tín dụng trung bình:** 48,7 tháng

**Phân bố theo phân khúc:**
* `employment_type`: Formal (2.632), Self-employed (1.393), Gig (1.069), Student (608), Unemployed (298)
* `region`: South (2.419), North (2.207), Central (1.374)
* `product_type`: Instant (2.535), Flex (1.962), Installment (1.503)

**Các biểu đồ đã xuất:**
* `default_rates_by_segment.pdf`: Tỷ lệ vỡ nợ theo 6 phân khúc khách hàng.
* `numerical_features_distribution.pdf`: Phân phối histogram của 6 biến số chính.

## 5. Công nghệ & Thư viện sử dụng
* **Ngôn ngữ:** Python 3
* **Xử lý dữ liệu:** `pandas`, `numpy`
* **Trực quan hóa:** `matplotlib`, `seaborn`
* **Học máy & Xử lý mất cân bằng:** `scikit-learn` (`LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`, `GridSearchCV`, `StratifiedKFold`, `ColumnTransformer`), `imblearn` (`SMOTE`, `RandomUnderSampler`, `ImbPipeline`)
* **Tái lập kết quả:** `RANDOM_STATE = 42`

## 6. Hướng dẫn Cài đặt & Chạy
```bash
# Cài đặt các thư viện cần thiết
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn

# Mở Jupyter Notebook và chạy các cell theo thứ tự
jupyter notebook
```

## 7. Các bước tiếp theo cần hoàn thiện
* [ ] Thay thế giá trị `999` bằng `NaN` và thực hiện điền khuyết (`imputation`) nhất quán cho các cột tài chính.
* [ ] Đồng bộ chú thích của cột `age` trong notebook và hiển thị nhóm giá trị thiếu trên biểu đồ EDA (`dropna=False`).
* [ ] Điều chỉnh định dạng số thập phân (`:.2f`) cho nhãn mean/median của các biến tỷ lệ trên histogram.
* [ ] Đóng gói toàn bộ bước tiền xử lý và `SMOTE` vào `ImbPipeline` để tránh rò rỉ dữ liệu khi huấn luyện và đánh giá mô hình bằng PR-AUC, ROC-AUC, F1-score.
