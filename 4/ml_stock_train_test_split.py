"""
【檔案名稱】ml_stock_train_test_split.py
【功能說明】
示範如何切分訓練集與測試集，
觀察模型在未知資料的表現。

【操作結果示意】
訓練誤差：MSE = 0.5
測試誤差：MSE = 2.1 → 過擬合警示

【劇情比喻】
李大蝦發現模型太會背歷史，
但遇到新資料就不靈了，
他學到「學太快」也會出錯。
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

np.random.seed(42)
prices = np.cumsum(np.random.randn(100) * 2 + 150)
X, y = [], []
window = 5
for i in range(len(prices) - window):
    X.append(prices[i:i+window])
    y.append(prices[i+window])
X, y = np.array(X), np.array(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

print("訓練集 MSE:", round(mean_squared_error(y_train, y_train_pred), 3))
print("測試集 MSE:", round(mean_squared_error(y_test, y_test_pred), 3))
