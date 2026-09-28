import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# 1. READ DATA & PREPROCESS
df = pd.read_csv("HAND_CODING\\Iris.csv")
df = df.drop('Id', axis=1)

X = df.iloc[:, :-1].values
Y = df.iloc[:, -1].values.reshape(-1, 1)

encoder = OneHotEncoder(sparse_output=False)
Y = encoder.fit_transform(Y)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# 2. NEURAL NETWORK IMPLEMENTATION
class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.W1 = np.random.rand(self.input_size, self.hidden_size)
        self.b1 = np.zeros((1, self.hidden_size))

        self.W2 = np.random.rand(self.hidden_size, self.output_size)
        self.b2 = np.zeros((1, self.output_size))

    def sigmoid(self, Z):
        return 1 / (1 + np.exp(-Z))

    def sigmoid_derivative(self, Y):
        return Y * (1 - Y)

    def feedforward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self.sigmoid(self.Z1)

        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.sigmoid(self.Z2)

        self.Y_pred = self.A2

        return self.Y_pred

    def backward(self, X, Y, lr):
        self.dZ2 = (self.Y_pred - Y) * self.sigmoid_derivative(self.Y_pred)
                                                                                   
        self.dW2 = 1 / X.shape[0] * np.dot(self.A1.T, self.dZ2)                                      
        self.db2 = 1 / X.shape[0] * np.sum(self.dZ2, axis=0, keepdims=True)                          
        
        self.dZ1 = np.dot(self.dZ2, self.W2.T) * self.sigmoid_derivative(self.A1)
        self.dW1 = 1 / X.shape[0] * np.dot(X.T, self.dZ1)
        self.db1 = 1 / X.shape[0] * np.sum(self.dZ1, axis=0, keepdims=True)
        
        self.W2 -= lr * self.dW2
        self.b2 -= lr * self.db2
        self.W1 -= lr * self.dW1
        self.b1 -= lr * self.db1

    def train(self, X, Y, epochs, lr):
        for epoch in range(epochs):
            output = self.feedforward(X)
            self.backward(X, Y, lr)
            if epoch % 1000 == 0:
                loss = np.mean((output - Y) ** 2)
                print(f"Epoch {epoch}, Loss: {loss}")

# 3. TRAINING AND EVALUATION
nn = NeuralNetwork(X_train.shape[1], 10, Y_train.shape[1])
print("Training Neural Network on Iris Dataset...")
nn.train(X_train, Y_train, epochs=10000, lr=0.1)

Y_pred = nn.feedforward(X_test)
Y_pred_classes = np.argmax(Y_pred, axis=1)
Y_test_classes = np.argmax(Y_test, axis=1)

accuracy = np.mean(Y_pred_classes == Y_test_classes)
print(f"Test Accuracy: {accuracy * 100:.2f}%")
