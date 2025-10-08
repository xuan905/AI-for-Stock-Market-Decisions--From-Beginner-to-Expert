"""
【檔案名稱】ml_stock_linear_regression.py
【功能說明】
利用 sklearn 的 LinearRegression 模型，
根據前 5 日股價預測第 6 日價格。

【重點學習】
監督式學習的核心流程：
資料準備 → 建模 → 訓練 → 評估。

【操作結果示意】
實際價格：154.3
預測價格：153.9
R² = 0.92, MSE = 1.5

【劇情比喻】
李大蝦第一次體驗 AI 幫忙「猜明天的股價」，
他覺得像是市場天氣預報，
不一定準，但方向開始明朗。
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 模擬股價資料
np.random.seed(42)
prices = np.cumsum(np.random.randn(50) * 2 + 150)

# 準備特徵與標籤
X, y = [], []
window = 5
for i in range(len(prices) - window):
    X.append(prices[i:i+window])
    y.append(prices[i+window])
X, y = np.array(X), np.array(y)

# 建立與訓練模型
model = LinearRegression()
model.fit(X, y)

# 預測
y_pred = model.predict(X)
print("R²:", round(r2_score(y, y_pred), 3))
print("MSE:", round(mean_squared_error(y, y_pred), 3))
print(f"實際價格: {y[-1]:.2f}, 預測價格: {y_pred[-1]:.2f}")
