# Hand-Coding Machine Learning (Học máy từ đầu)

Kho lưu trữ chứa các mã nguồn tự cài đặt (from-scratch / hand-coded) các thuật toán Học máy (Machine Learning) cơ bản bằng **Python** và **NumPy**, cùng các tập dữ liệu mẫu và thử nghiệm mô hình thực tế.

---


## 🧠 Chi tiết các thuật toán & Mã nguồn

### 1. `KNN.py` — K-Nearest Neighbors (Phân loại K láng giềng gần nhất)
* **Phương thức**: Cài đặt hoàn toàn từ đầu không dùng thư viện mô hình có sẵn.
* **Các thành phần chính**:
  * Chuẩn hóa và làm sạch dữ liệu: Điền khuyết (`median` cho số, `mode` cho phân loại), One-Hot Encoding.
  * Chuẩn hóa Z-Score (`standardize_fit_transform` & `standardize_transform`).
  * Đo khoảng cách Euclid (`euclidean_distance`) và thuật toán bỏ phiếu lấy nhãn đa số (`get_k_neighbors`, `predict`).
  * Đánh giá ma trận nhầm lẫn Confusion Matrix (`evaluate_model`).
* **Dữ liệu áp dụng**: `Heart.csv` (chẩn đoán có/không có bệnh tim `AHD`).

### 2. `random_forest.py` — Decision Tree & Random Forest
* **Phương thức**: Xây dựng cấu trúc cây quyết định từ cấu trúc nút `Node` và mở rộng sang Rừng ngẫu nhiên.
* **Các thành phần chính**:
  * `Node`: Lưu chỉ số thuộc tính, ngưỡng cắt, nhánh trái/phải và giá trị dự đoán lá.
  * `DecisionTree`: Tìm phân chia tốt nhất dựa trên **Gini Impurity** (`_gini`, `_gini_gain`), chọn tập thuộc tính ngẫu nhiên (Feature Subsampling) và đệ quy xây dựng cây (`_grow_tree`).
  * `RandomForest`: Áp dụng kỹ thuật lấy mẫu có hoàn lại (Bootstrap Aggregation / Bagging) để huấn luyện nhiều cây song song và tổng hợp kết quả bằng biểu quyết đa số (Majority Voting).
* **Dữ liệu áp dụng**: `Heart.csv`.

### 3. `Simple_Linear_Regression.py` — Hồi quy tuyến tính đơn biến
* **Phương thức**: Tối ưu trọng số $w$ và bias $b$ bằng thuật toán Hạ độ dốc (Gradient Descent).
* **Các thành phần chính**:
  * Hỗ trợ 2 hàm mất mát phổ biến:
    * **MSE** (Mean Squared Error) và đạo hàm tương ứng.
    * **MAE** (Mean Absolute Error) sử dụng hàm dấu (`sign`).
  * Vòng lặp huấn luyện linh hoạt cho phép tùy chọn Learning Rate và số Epoch.
  * Hiển thị bảng Loss qua các epoch (đầu, giữa, cuối) và vẽ đồ thị hồi quy khớp với dữ liệu thực nghiệm bằng Matplotlib.
* **Dữ liệu áp dụng**: `data_training.csv`.

### 4. `simple_neural_network.py` — Mạng Nơ-ron nhân tạo (MLP)
* **Phương thức**: Cài đặt mạng Fully-Connected (1 tầng ẩn) và giải thuật lan truyền ngược (Backpropagation).
* **Các thành phần chính**:
  * Khởi tạo trọng số $W_1, W_2$ và bias $b_1, b_2$.
  * Hàm kích hoạt Sigmoid và đạo hàm Sigmoid Derivative.
  * Lan truyền xuôi (`feedforward`) và Lan truyền ngược (`backward`) để tính gradient và cập nhật trọng số.
  * Dự đoán đa lớp bằng `np.argmax`.
* **Dữ liệu áp dụng**: `Iris.csv` (chuẩn hóa dữ liệu bằng `StandardScaler`, mã hóa nhãn bằng `OneHotEncoder`).

### 5. `Gradient_descent_sample_code.py` — Hồi quy dự đoán điểm học tập
* **Phương thức**: Thử nghiệm Hồi quy tuyến tính bằng Scikit-learn (`linear_model.LinearRegression`).
* **Các thành phần chính**:
  * Đọc và trích xuất các đặc trưng: `G1`, `G2`, `studytime`, `failures`, `absences` để dự đoán điểm thi cuối kỳ `G3`.
  * Huấn luyện mô hình, lưu và tải mô hình bằng `pickle` (`studentmodel.pickle`).
  * Trực quan hóa mối tương quan giữa số buổi vắng mặt (`absences`) và điểm thi cuối kỳ `G3`.
* **Dữ liệu áp dụng**: `student-mat.csv`.

---

## 📊 Mô tả các tập dữ liệu

| Tập dữ liệu | Kích thước | Mô tả | Ứng dụng trong project |
| :--- | :--- | :--- | :--- |
| `data_training.csv` | 100 mẫu | Gồm 2 cột `x`, `y` tương quan tuyến tính | Huấn luyện Linear Regression với Gradient Descent |
| `Heart.csv` | 303 mẫu | 14 thuộc tính lâm sàng tim mạch (`Age`, `Sex`, `Chol`, `RestBP`, v.v.), nhãn `AHD` (Yes/No) | Phân loại bệnh tim bằng KNN và Random Forest |
| `Iris.csv` | 150 mẫu | 4 thuộc tính chiều dài/rộng đài và cánh hoa, nhãn loài (`Species`) | Phân loại 3 loài hoa bằng Simple Neural Network |
| `student-mat.csv` | 395 mẫu | Các thông số học tập, xã hội, điểm thi của học sinh | Dự đoán điểm số môn Toán |


