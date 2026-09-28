import numpy as np
import pandas as pd
from collections import Counter


# MODULE 1: CẤU TRÚC NODE 
class Node:
    # Hàm khởi tạo Node
    def __init__(self, feature = None, threshold = None, left =  None, right = None, *, value = None):   
        # Thuộc tính mỗi Node
        self.feature_idx = feature 
        self.threshold = threshold  
        self.left = left            
        self.right = right          
        self.value = value     # Giá trị dự đoán nếu là Leaf Node

    # Hàm kiểm tra Leaf Node
    def is_leaf_node(self):
        return self.value is not None


# MODULE 2: DECISION TREE

class DecisionTree:
    # Hàm khởi tạo cây
    def __init__(self, min_samples_split = 2, max_depth = 100, n_features = None):
        self.min_samples_split = min_samples_split # Số leaf tối thiểu
        self.max_depth = max_depth                 # Số tầng tối đa
        self.n_features = n_features               # Số features được random
        self.root = None                           # Root Node

   # Hàm tạo đặc trưng cho cây
    def fit(self, X, y):
        if self.n_features is None:
            self.n_features = int(np.sqrt(X.shape[1]))
        else:
            self.n_features = int(max(1, X.shape[1]//3))
            
        self.root = self._grow_tree(X, y)
    
    # Hàm xây cây dùng đệ quy
    def _grow_tree(self, X, y, depth=0):
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))

        # Điều kiện dừng đệ quy
        if (depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split):
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        # Random features cho mỗi node
        feat_idxs = np.random.choice(n_feats, self.n_features, replace=False)

        # Tìm quy tắc chia tốt nhất
        best_feat, best_thresh = self._best_split(X, y, feat_idxs)

        if best_feat is None or best_thresh is None:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        # Tạo các nhánh đệ quy
        left_idxs, right_idxs = self._split(X[:, best_feat], best_thresh)
        left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth + 1)
        return Node(best_feat, best_thresh, left, right)
    
    # Hàm tìm quy tắc chia tốt nhất
    def _best_split(self, X, y, feat_idxs):
        best_gain = -1     
        split_idx, split_thresh = None, None

        for feat_idx in feat_idxs:     
            thresholds = np.unique(X[:, feat_idx])
            for threshold in thresholds:     # Lặp qua các chỉ số để chọn ngưỡng tốt nhất
                left_idxs, right_idxs = self._split(X[:, feat_idx], threshold)

                if len(left_idxs) == 0 or len(right_idxs) == 0:
                    continue

                gain = self._gini_gain(y, left_idxs, right_idxs)
                if gain > best_gain:     # Cập nhật ngưỡng có best gain
                    best_gain = gain
                    split_idx = feat_idx
                    split_thresh = threshold

        return split_idx, split_thresh

    # Hàm tìm Gini Gain       
    def _gini_gain(self, y, left, right):
        weight_left = len(left) / len(y)
        weight_right = len(right) / len(y)
        return self._gini(y) - (weight_left * self._gini(y[left]) + weight_right * self._gini(y[right]))

    def _gini(self, y):
        counts = np.bincount(y)
        probs = counts / len(y)
        return 1 - np.sum(probs**2)  

    # Hàm chia dữ liệu theo ngưỡng
    def _split(self, X_column, split_thresh):
        left_idxs = np.argwhere(X_column <= split_thresh).flatten()
        right_idxs = np.argwhere(X_column > split_thresh).flatten()
        return left_idxs, right_idxs

    # Hàm tìm nhãn xuất hiện nhiều nhất
    def _most_common_label(self, y):
        counter = Counter(y)
        return counter.most_common(1)[0][0]

    # Hàm dự đoán nhãn cho từng mẫu
    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])

    # Hàm duyệt cây
    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value
        
        if x[node.feature_idx] <= node.threshold:
            return self._traverse_tree(x, node.left)
        else:
            return self._traverse_tree(x, node.right)


# MODULE 3: RANDOM FOREST 

class RandomForest:
    # Hàm khởi tạo Rừng
    def __init__(self, n_trees = 100, max_depth = 10, min_samples_split = 2, n_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.trees = [] 

    # Hàm trồng cây trong rừng
    def fit(self, X, y):
        self.trees = []
        for i in range(self.n_trees):                                            
            X_sample, y_sample = self._bootstrap_samples(X, y)
            
            tree = DecisionTree(max_depth=self.max_depth,
                                min_samples_split=self.min_samples_split,
                                n_features=self.n_features)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)
    
    # Hàm lấy mẫu có hoàn lại
    def _bootstrap_samples(self, X, y):
        n_samples = X.shape[0]
        idxs = np.random.choice(n_samples, n_samples, replace=True)
        return X[idxs], y[idxs]

    # Hàm dự đoán nhãn cho tất cả mẫu
    def predict(self, X):
        tree_preds = np.array([tree.predict(X) for tree in self.trees])     # Mảng 2D với n_trees hàng và n_samples cột
        tree_preds = np.swapaxes(tree_preds, 0, 1)     # Chuyển vị ma trận dự đoán

        predictions = np.array([self._most_common_label(pred) for pred in tree_preds])     # Lấy mảng dự đoán 1D cuối cùng cho từng mẫu theo số phiếu nhiều nhất
        return predictions

    # Hàm tìm nhãn xuất hiện nhiều nhất    
    def _most_common_label(self, y):
        counter = Counter(y)
        return counter.most_common(1)[0][0]


# MODULE 4: ĐÁNH GIÁ

def evaluate_model(y_true, y_pred):
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))

    conf_matrix = np.array([[TN, FP], 
                            [FN, TP]])
    return conf_matrix


# MODULE 5: PREPROCESSING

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


# MODULE 6: MAIN

if __name__ == "__main__":
    try:
        X, y = normalize_data("Heart.csv")
    except FileNotFoundError:
        print("NOT FOUND FILE!")
        exit()

    X_train, X_test, y_train, y_test = split_train_test(X, y, test_size = 0.2)

    model = RandomForest(n_trees = 100, max_depth = 10, min_samples_split = 2)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    
    # Trích xuất và biểu diễn duy nhất Confusion Matrix
    CM = evaluate_model(y_test, y_pred)
    
    print("=" * 40)
    print("             RANDOM FOREST")
    print("=" * 40)
    print(f"                 Dự đoán: 0 | Dự đoán: 1")
    print("-" * 40)
    print(f"Thực tế: 0 (TN/FP) | {CM[0, 0]:^8} | {CM[0, 1]:^8}")
    print(f"Thực tế: 1 (FN/TP) | {CM[1, 0]:^8} | {CM[1, 1]:^8}")
    print("=" * 40)