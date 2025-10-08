"""
功能：將股價時間序列轉為分類標籤（上漲=1，下跌=0）
概念：分類問題資料前處理 — 將連續股價轉為離散方向
劇情比喻：李大蝦觀察股價曲線，為每一天貼上「漲派」或「跌派」標籤。
"""

import pandas as pd
import numpy as np

# 模擬股價資料
np.random.seed(42)
dates = pd.date_range("2025-01-01", periods=10)
prices = np.cumsum(np.random.randn(10)) + 100  # 模擬價格

df = pd.DataFrame({"date": dates, "close": prices})

# 產生漲跌標籤
df["label"] = (df["close"].shift(-1) > df["close"]).astype(int)
df = df.dropna()

print(df)
