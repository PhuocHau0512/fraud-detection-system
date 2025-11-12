# 🎯 Hệ Thống Phát Hiện Gian Lận Giao Dịch - Nhóm 07 _“Phát hiện gian lận – Bảo vệ tài chính”_ 

Ứng dụng học máy trong phát hiện bất thường sử dụng các thuật toán Machine Learning

---
## Mục lục: 
1. Giới thiệu
2. Tính năng
3. Cài đặt
4. Cấu trúc dự án
5. Sử dụng
---
## 1. Giới Thiệu
Dự án **Hệ Thống Phát Hiện Gian Lận Giao Dịch** sử dụng các thuật toán Machine Learning để phát hiện các giao dịch bất thường trong dữ liệu thẻ tín dụng. Ứng dụng được xây dựng bằng **Python** và giao diện **Streamlit**.

## Mục Tiêu
- Xây dựng hệ thống phát hiện gian lận tự động  
- So sánh hiệu suất nhiều thuật toán anomaly detection  
- Cung cấp giao diện trực quan cho người dùng  
- Demo khả năng phát hiện gian lận thời gian thực  
---
## 2. Tính Năng

### Giao Diện Người Dùng
- Dashboard tổng quan với metrics trực quan  
- Phân tích dữ liệu với biểu đồ tương tác  
- Huấn luyện và so sánh đa mô hình  
- Phát hiện gian lận thời gian thực  
- Đánh giá hiệu suất mô hình chi tiết  

### Thuật Toán Hỗ Trợ
- Isolation Forest – Phát hiện điểm bất thường  
- Local Outlier Factor (LOF) – Phát hiện cục bộ  
- One-Class SVM – Phân loại một lớp  
- So sánh đa mô hình – Đánh giá hiệu suất  

### Trực Quan Hóa
- Biểu đồ phân phối gian lận  
- Phân tích số tiền giao dịch  
- Ma trận tương quan features  
- Bảng so sánh hiệu suất  
- Gauge đánh giá rủi ro  
---
## 3. Cài Đặt

### Yêu Cầu Hệ Thống
- Python 3.8 -> 3.11 
- RAM: 4GB+ (khuyến nghị 8GB)  
- Disk: 500MB trống  

### Bước 1: Clone Repository
```bash
git clone https://github.com/PhuocHau0512/fraud-detection-system.git
cd Nhom07
```

### Bước 2: Tạo Virtual Environment (Khuyến nghị)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Bước 3: Cài Đặt Thư Viện
```bash
pip install -r requirements.txt
```

### Bước 4: Download Dataset
```bash
python models/train_models.py
```
Hoặc download thủ công từ [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

## 4. Cấu Trúc Dự Án
```
Nhom07/
├── app.py
├── requirements.txt
├── models/
│   ├── train_models.py
│   └── model.pkl
├── data/
│   └── creditcard.csv
├── utils/
│   ├── preprocessing.py
│   └── visualization.py
└── static/
    └── style.css
```
---
## 5. Sử Dụng

### Khởi Chạy Ứng Dụng
```bash
streamlit run app.py
```
Truy cập: http://localhost:8501

### Hướng Dẫn
1. **Tổng Quan** – Xem thống kê hệ thống  
2. **Phân Tích Dữ Liệu** – Biểu đồ, ma trận tương quan  
3. **Huấn Luyện Mô Hình** – Isolation Forest, LOF, SVM  
4. **Phát Hiện Gian Lận** – Dự đoán theo giao dịch  
5. **Đánh Giá Hiệu Suất** – Precision, Recall, F1, AUC  

## Dataset
- **Nguồn:** Kaggle Credit Card Fraud Detection  
- **Số lượng:** 284,807 giao dịch  
- **Gian lận:** 492 (0.172%)  
- **Features:** 31 columns  

## Thuật Toán

### 1. Isolation Forest
```python
IsolationForest(
    n_estimators=100,
    contamination=0.01,
    random_state=42
)
```

### 2. Local Outlier Factor (LOF)
```python
LocalOutlierFactor(
    n_neighbors=20,
    contamination=0.01,
    novelty=True
)
```

### 3. One-Class SVM
```python
OneClassSVM(
    nu=0.05,
    kernel='rbf',
    gamma='scale'
)
```

## Đánh Giá Hiệu Suất
-  Precision – Độ chính xác  
-  Recall – Độ bao phủ  
-  F1-Score – Trung bình điều hòa  
-  AUC-ROC – Diện tích dưới đường cong  
-  Training Time – Thời gian huấn luyện  

## Xử Lý Lỗi
1. **ModuleNotFoundError:** `pip install -r requirements.txt`  
2. **Dataset không tồn tại:** `python models/train_models.py`  
3. **MemoryError:** Giảm kích thước dataset  
4. **Streamlit không chạy:** `streamlit run app.py --server.port 8501`  

## Tùy Chỉnh
- Thêm thuật toán mới trong `models/train_models.py`  
- Thay đổi giao diện trong `static/style.css`  
- Tích hợp dataset mới trong `utils/preprocessing.py`  

## API Documentation
```python
# Input: Feature vector
features = [v1, v2, ..., v28, time, amount]

# Output: Dictionary kết quả
{
    'IsolationForest': 'Gian lận',
    'LocalOutlierFactor': 'Bình thường',
    'OneClassSVM': 'Gian lận',
    'Consensus': 'HIGH_RISK'
}
```
---
## Đóng Góp
1. Fork repository  
2. Tạo feature branch  
3. Commit & Push  
4. Tạo Pull Request  
---
## 👥 Thành Viên Nhóm 07
- Trưởng nhóm: Nguyễn Dương Nhật Khoa - 2033222105
- Thành viên:  Phạm Trịnh Thanh Duy - 2033220718
- Thành viên:  Lê Phước Hậu - 2033221314
- Thành viên:  Khà Thị Hương - 2033221824
- Thành viên:  Lê Thị Hưởng - 2033221863
- Thành viên:  Hà Đặng Bích Huyền - 2033221727
---
## Acknowledgments
- Dataset: Kaggle Credit Card Fraud Detection  
- Streamlit: Documentation  
- Scikit-learn: Machine Learning in Python  
---
## Liên Hệ
**Nhóm 07 – Fraud Detection System**  
📧 Email: lephuochau5122004@gmail.com  
🌐 GitHub: https://github.com/PhuocHau0512/
🔗 Project: https://github.com/PhuocHau0512/fraud-detection-system.git


 
