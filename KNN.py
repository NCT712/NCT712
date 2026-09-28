import numpy as np
import pandas as pd


# MODULE 1: PREPROCESSING

# Hàm chuẩn hoá dữ liệu
def normalize_data(filepath):
    df = pd.read_csv(filepath)

    # Xử lý Target (Chữ -> Số)
    if 'AHD' in df.columns:
        df['AHD'] = df['AHD'].map({'Yes': 1, 'No': 0})
    
    # Xử lý cột khuyết dữ liệu
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())     # Cột số -> Điền bằng Trung vị
        else:
            df[col] = df[col].fillna(df[col].mode()[0])     # Cột khác số -> Điền bằng Mode
   
    # One-Hot Encoding cho các cột không phải số
    new_cols = df.select_dtypes(exclude=['number']).columns
    if len(new_cols) > 0:
        df = pd.get_dummies(df, columns=new_cols, drop_first=True)
        
    # Tách Features và Target
    X = df.drop(columns=['AHD']).values.astype(float)
    y = df['AHD'].values.astype(int)
    return X, y

# Hàm chia tập Train và Test
def split_train_test(X, y, test_size = 0.2): 
    split_idx = int(len(X) * (1 - test_size))
    
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    return X_train, X_test, y_train, y_test

# Hàm chuẩn hoá dùng Z-score cho tập Train
def standardize_fit_transform(X_train):
    mean = np.mean(X_train, axis = 0)     # Tính trung bình của từng cột
    std = np.std(X_train, axis = 0)     # Tính độ lệch chuẩn của từng cột
    
    X_train_scaled = (X_train - mean) / (std + 1e-8)
    return X_train_scaled, mean, std

# Hàm chuẩn hoá dùng Z-score cho tập Test
def standardize_transform(X_test, mean, std):
    return (X_test - mean) / (std + 1e-8)     # Dùng mean và std của tập Train để scale tập Test


# MODULE 2: K-NEAREST NEIGHBORS

# Hàm tính khoảng cách giữa 2 điểm
def euclidean_distance(point1, point2):
    squared = [(a - b) ** 2 for a, b in zip(point1, point2)]
    return np.sqrt(sum(squared))

# Hàm lấy nhãn của K điểm gần nhất
def get_k_neighbors(X_train, y_train, test_point, k):
    distances = []
    
    for train_point, label in zip(X_train, y_train):
        dist = euclidean_distance(test_point, train_point)
        distances.append((dist, label))
    
    distances.sort()     # Sắp xếp theo khoảng cách tăng dần
    
    neighbors_labels = [distances[i][1] for i in range(k)]     
    return neighbors_labels

# Hàm dự đoán nhãn cho tập Test
def predict(X_train, y_train, X_test, k):
    predictions = []
    for test_point in X_test:
        neighbors = get_k_neighbors(X_train, y_train, test_point, k)
        
        # Bỏ phiếu cho nhãn xuất hiện nhiều nhất cho từng mẫu
        count_0 = neighbors.count(0)
        count_1 = neighbors.count(1)

        predicted_label = 0 if count_0 > count_1 else 1
        predictions.append(predicted_label)
        
    return predictions


# MODULE 3: ĐÁNH GIÁ

def evaluate_model(y_true, y_pred):
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))

    conf_matrix = np.array([[TN, FP], 
                            [FN, TP]])
    return conf_matrix


# MODULE 4: MAIN

if __name__ == "__main__":
    try:
        X, y = normalize_data('Heart.csv')
    except FileNotFoundError:
        print("NOT FOUND FILE!")
        exit()

    X_train, X_test, y_train, y_test = split_train_test(X, y, test_size = 0.2)

    X_train_scaled, mean_train, std_train = standardize_fit_transform(X_train)
    X_test_scaled = standardize_transform(X_test, mean_train, std_train)
    
    # Chọn K và dự đoán 
    K = 10   
    y_pred = predict(X_train_scaled, y_train, X_test_scaled, K)

    CM = evaluate_model(y_test, np.array(y_pred))
    
    print("=" * 40)
    print("                  KNN")
    print("=" * 40)
    print(f"                Dự đoán: 0 | Dự đoán: 1")
    print("-" * 40)
    print(f"Thực tế: 0 (TN/FP) | {CM[0,0]:^8} | {CM[0,1]:^8}")
    print(f"Thực tế: 1 (FN/TP) | {CM[1,0]:^8} | {CM[1,1]:^8}")
    print("=" * 40)