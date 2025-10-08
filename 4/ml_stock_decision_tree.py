"""
【檔案名稱】ml_stock_decision_tree.py
【功能說明】
使用 DecisionTreeRegressor 模型，預測股價非線性走勢。

【重點學習】
了解模型如何自動劃分資料區間。

【操作結果示意】
R² = 0.87
樹深度 = 6

【劇情比喻】
李大蝦覺得決策樹像個資深分析師，
能在市場混亂中冷靜判斷：
「當連跌 3 天且成交量減少時，隔天反彈機率高。」
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score

np.random.seed(42)
prices = np.cumsum(np.random.randn(50) * 2 + 150)

X, y = [], []
window = 5
for i in range(len(prices) - window):
    X.append(prices[i:i+window])
    y.append(prices[i+window])
X, y = np.array(X), np.array(y)

model = DecisionTreeRegressor(max_depth=6, random_state=42)
model.fit(X, y)

y_pred = model.predict(X)
print("R²:", round(r2_score(y, y_pred), 3))
print("樹深度:", model.get_depth())
