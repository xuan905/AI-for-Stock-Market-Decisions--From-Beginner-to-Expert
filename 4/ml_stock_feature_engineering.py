"""
【檔案名稱】ml_stock_feature_engineering.py
【功能說明】
加入技術指標 (MA, RSI) 作為新特徵，
提升模型預測表現。

【操作結果示意】
MAE：0.9 → 準確率明顯提升
R²：0.95

【劇情比喻】
李大蝦發現，
AI 模型就像交易者，
要懂「市場的體感」，
移動平均代表趨勢，RSI 代表壓力。
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

np.random.seed(42)
prices = np.cumsum(np.random.randn(100) * 2 + 150)
df = pd.DataFrame({"price": prices})

# 計算移動平均與 RSI
df["MA5"] = df["price"].rolling(5).mean()
df["MA10"] = df["price"].rolling(10).mean()

# RSI 指標
delta = df["price"].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
rs = gain.rolling(14).mean() / loss.rolling(14).mean()
df["RSI"] = 100 - (100 / (1 + rs))

df = df.dropna()

X = df[["MA5", "MA10", "RSI"]].values
y = df["price"].values

model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)

print("MAE:", round(mean_absolute_error(y, y_pred), 3))
print("R²:", round(r2_score(y, y_pred), 3))
