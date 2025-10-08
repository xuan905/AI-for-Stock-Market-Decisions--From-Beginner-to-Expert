"""
功能說明：
計算主要技術指標：SMA、EMA、RSI、MACD。

學習要點：
- 建立技術指標欄位
- 瞭解每個指標在市場中的意義
"""

import yfinance as yf
import pandas as pd

symbol = "AAPL"
data = yf.download(symbol, start="2025-01-01", end="2025-09-30")

# 簡單移動平均
data["SMA_20"] = data["Close"].rolling(window=20).mean()

# 指數平滑移動平均
data["EMA_20"] = data["Close"].ewm(span=20, adjust=False).mean()

# RSI 指標
delta = data["Close"].diff()
gain = delta.clip(lower=0)
loss = -1 * delta.clip(upper=0)
rs = gain.rolling(14).mean() / loss.rolling(14).mean()
data["RSI"] = 100 - (100 / (1 + rs))

# MACD 指標
ema12 = data["Close"].ewm(span=12, adjust=False).mean()
ema26 = data["Close"].ewm(span=26, adjust=False).mean()
data["MACD"] = ema12 - ema26

print(data[["Close", "SMA_20", "EMA_20", "RSI", "MACD"]].tail())
