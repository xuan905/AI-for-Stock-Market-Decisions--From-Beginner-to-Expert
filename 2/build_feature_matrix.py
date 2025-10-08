"""
功能說明：
將技術指標整合成機器學習可使用的特徵矩陣 (feature matrix)。

學習要點：
- 統一欄位格式
- 準備輸入 X, y 給模型訓練使用
"""

import yfinance as yf
import pandas as pd

symbol = "AAPL"
data = yf.download(symbol, start="2025-01-01", end="2025-09-30")

# 建立技術指標
data["SMA_20"] = data["Close"].rolling(window=20).mean()
data["EMA_20"] = data["Close"].ewm(span=20, adjust=False).mean()
data["Return"] = data["Close"].pct_change()

# 移除缺失值
data = data.dropna()

# 建立特徵矩陣 X 與標籤 y
X = data[["SMA_20", "EMA_20", "Return"]]
y = (data["Close"].shift(-1) > data["Close"]).astype(int)

print("特徵矩陣 X：")
print(X.head())

print("\n標籤 y：")
print(y.head())
