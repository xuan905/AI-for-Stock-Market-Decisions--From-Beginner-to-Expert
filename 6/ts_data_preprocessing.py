"""
功能：生成股價時序資料，標準化並建立序列資料集
概念：LSTM/GRU/Temporal CNN 需要序列資料作為輸入
劇情比喻：李大蝦將股價編成音符序列，為 AI 演奏做準備
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# 模擬股價
np.random.seed(42)
prices = np.cumsum(np.random.randn(100)) + 100
dates = pd.date_range("2025-01-01", periods=100)
df = pd.DataFrame({"date": dates, "close": prices})

# 標準化
scaler = MinMaxScaler()
df["close_scaled"] = scaler.fit_transform(df[["close"]])

# 建立序列資料
def create_sequences(data, seq_length=5):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

seq_length = 5
X, y = create_sequences(df["close_scaled"].values, seq_length)
print("X shape:", X.shape)
print("y shape:", y.shape)
