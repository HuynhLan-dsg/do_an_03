# DA03 - Trái Tim Kể Chuyện
## Học Máy Chẩn Đoán Bệnh Tim Bằng PCA Và Decision Tree

---

# Thành Viên Nhóm

| STT | Họ tên | Nhiệm vụ |
|------|----------|----------|
| 1 | Huỳnh Văn Lân | Data Audit, EDA, Tiền xử lý dữ liệu, PCA, API dữ liệu, API PCA, README |
| 2 | Phạm Lương Minh Tiến | Decision Tree, Thực nghiệm, API huấn luyện, API dự đoán |
| 3 | Đoàn Dương Gia | Baseline Model, Visualization, Frontend Web, Testing |

---

# Mục Tiêu Đề Tài

Xây dựng hệ thống hỗ trợ chẩn đoán bệnh tim sử dụng:

- Principal Component Analysis (PCA)
- Decision Tree

Mục tiêu nghiên cứu:

Đánh giá tác động của PCA đến hiệu quả phân loại của Decision Tree trên bộ dữ liệu Heart Disease.

---

# Bộ Dữ Liệu

Nguồn:

UCI Heart Disease Dataset

File sử dụng:

```text
data/raw/processed.cleveland.data
```

Thông tin:

- 303 mẫu
- 13 thuộc tính đầu vào
- 1 nhãn dự đoán (num)
- 6 giá trị thiếu

Các mức nhãn:

| Giá trị | Ý nghĩa |
|----------|----------|
| 0 | Không mắc bệnh tim |
| 1 | Bệnh tim mức 1 |
| 2 | Bệnh tim mức 2 |
| 3 | Bệnh tim mức 3 |
| 4 | Bệnh tim mức 4 |

---

# Cấu Trúc Dự Án

```text
do_an_DA03/
│
├── analysis/
│   ├── 01_eda.ipynb
│   └── ve_hinh.py
│
├── app/
│   ├── main.py
│   │
│   ├── api/
│   │   ├── du_lieu.py
│   │   ├── giam_chieu.py
│   │   ├── huan_luyen.py
│   │   └── du_doan.py
│   │
│   ├── templates/
│   │
│   └── statics/
│       ├── css/
│       ├── js/
│       └── images/
│
├── data/
│   ├── raw/
│   │   └── processed.cleveland.data
│   ├── nap.py
│   └── tien_xu_ly.py
│
├── experiments/
│   ├── pca_experiment.py
│   ├── decision_tree_experiment.py
│   └── compare_model.py
│
├── models/
│   ├── giam_chieu.py
│   ├── decision_tree.py
│   └── baseline.py
│
├── results/
│   └── pca_cumulative_variance.png
│
├── tests/
│   ├── test_pca.py
│   ├── test_pca_khop_sklearn.py
│   └── test_decision_tree.py
│
├── requirements.txt
└── README.md
```

---

# Cài Đặt Môi Trường

## 1. Clone Repository

```bash
git clone <repository_url>
```

## 2. Tạo Virtual Environment

```bash
python -m venv .venv
```

## 3. Kích Hoạt

PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

## 4. Cài Thư Viện

```bash
pip install -r requirements.txt
```

---

# Tiền Xử Lý Dữ Liệu

File:

```text
data/tien_xu_ly.py
```

Các bước:

1. Đọc dữ liệu.
2. Thay dấu ? bằng NaN.
3. Chuyển về kiểu số.
4. Điền giá trị thiếu bằng Median.
5. Tách X và y.
6. Chia Train/Test.
7. Chuẩn hóa bằng StandardScaler.

Kết quả:

```text
X_train: (242,13)

X_test: (61,13)

y_train: (242,)

y_test: (61,)
```

---

# PCA Tự Hiện Thực

File:

```text
models/giam_chieu.py
```

Không sử dụng:

```python
from sklearn.decomposition import PCA
```

Thuật toán được hiện thực bằng:

```python
numpy.linalg.svd()
```

Các bước:

1. Tính Mean.
2. Center dữ liệu.
3. Thực hiện SVD.
4. Chọn k Principal Components.
5. Chiếu dữ liệu lên không gian mới.
6. Tính Explained Variance Ratio.
7. Tính Cumulative Variance.

---

# Kiểm Thử PCA

Thực thi:

```bash
python -m tests.test_pca
```

Kết quả:

```text
Shape cũ:
(100,13)

Shape mới:
(100,5)
```

---

# Thí Nghiệm PCA

Thực thi:

```bash
python -m experiments.pca_experiment
```

Kết quả:

```text
k=2  : 36.71%
k=3  : 46.30%
k=4  : 54.90%
k=5  : 62.59%
k=6  : 69.47%
k=7  : 75.98%
k=8  : 81.80%
k=9  : 86.80%
k=10 : 91.08%
k=11 : 94.42%
k=12 : 97.45%
k=13 :100.00%
```

Kết luận:

```text
Số Component đầu tiên đạt trên 95%

k = 12
```

Tỉ lệ phương sai giữ lại:

```text
97.45%
```

Biểu đồ kết quả:

```text
results/pca_cumulative_variance.png
```
## So Sánh Với Scikit-Learn

Thực thi:

```bash
python -m tests.test_pca_khop_sklearn
```
Ket luan:
```
Variance Ratio của PCA tự viết và PCA của Scikit-Learn gần như giống nhau.
sai so trung binh 9.159339953157541e-17
Thuật toán PCA được hiện thực bằng NumPy và SVD cho kết quả tương đương PCA của thư viện Scikit-Learn.
```
--- 
```md # FastAPI Backend Swagger UI: ```text http://127.0.0.1:8000/docs
---
Cac API hien co
```
GET /du-lieu/thong-ke

GET /du-lieu/thong-ke-sau-xu-ly

GET /du-lieu/phan-bo-benh

GET /pca/best-k

GET /pca/k/{k}
```
---
Hinh Anh PCA:
```
# Hình Ảnh Kết Quả

Biểu đồ phương sai tích lũy:

```text
results/pca_cumulative_variance.png
```


---

# Decision Tree

File:

```text
models/decision_tree.py
```

Thuật toán sử dụng:

```text
Gini Index
```

Các chức năng:

- Tính Gini.
- Tìm Best Split.
- Xây dựng cây bằng đệ quy.
- Dự đoán nhãn.

Người thực hiện:

```text
Phạm Lương Minh Tiến
```

---
# Kết Quả Thực Nghiệm

## So Sánh Các Mô Hình

| Mô hình | Accuracy | F1 Score |
|----------|----------|----------|
| Logistic Regression | 60.66% | 58.21% |
| Decision Tree tự viết | 57.38% | 56.46% |
| Decision Tree sklearn | 54.10% | 52.80% |
| PCA + Decision Tree | 52.46% | 53.39% |

## Nhận Xét

- Logistic Regression đạt kết quả cao nhất trên bộ dữ liệu Heart Disease.
- Decision Tree tự viết hoạt động tốt và cho kết quả cạnh tranh với thư viện Scikit-Learn.
- PCA giữ lại 97.45% phương sai nhưng không cải thiện hiệu quả của Decision Tree.
- Việc giảm chiều bằng PCA làm giảm nhẹ Accuracy và F1 Score.

---

# Cross Validation

Thực thi:

```bash
python -m experiments.cross_validation

# Baseline Model

File:

```text
models/baseline.py
```

Mục tiêu:

So sánh thuật toán tự viết với:

- Logistic Regression
- Decision Tree của Scikit-Learn

---

# So Sánh Mô Hình

File:

```text
experiments/compare_model.py
```

So sánh:

1. Decision Tree
2. PCA + Decision Tree
3. Baseline Models

Các chỉ số:

- Accuracy
- F1 Score
- Confusion Matrix

---

# Chạy Nhanh Toàn Bộ Dự Án

Kiểm thử PCA:

```bash
python -m tests.test_pca
```

Thí nghiệm PCA:

```bash
python -m experiments.pca_experiment
```

Huấn luyện Decision Tree:

```bash
python -m experiments.decision_tree_experiment
```

So sánh mô hình:

```bash
python -m experiments.compare_model
```

Chạy Web:

```bash
uvicorn app.main:app --reload
```

---

# Quy Định Làm Việc Nhóm

Không chỉnh sửa các file sau nếu chưa trao đổi:

```text
data/tien_xu_ly.py

models/giam_chieu.py
```

Mỗi thành viên chỉ làm ở phần được phân công.

---

# Quy Tắc Git

Lấy code mới:

```bash
git pull
```

Đẩy code:

```bash
git add .

git commit -m "message"

git push
```

Ví dụ:

```bash
git commit -m "feat: complete decision tree"

git commit -m "fix: update pca experiment"

git commit -m "docs: update readme"
```

---

# Tiến Độ Hiện Tại

- [x] Data Audit
- [x] EDA
- [x] Data Preprocessing
- [x] PCA bằng NumPy
- [x] PCA Experiment
- [ ] Decision Tree
- [ ] Baseline Model
- [ ] So sánh mô hình
- [ ] FastAPI
- [ ] Web Interface
- [ ] Báo cáo cuối kỳ