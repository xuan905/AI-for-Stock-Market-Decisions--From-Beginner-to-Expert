"""
功能說明：
視覺化技術指標與股價之間的關聯，幫助理解市場趨勢。

學習要點：
- 使用 Matplotlib 繪圖
- 同步顯示多個特徵
"""

import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

symbol = "AAPL"
data = yf.download(symbol, start="2025-01-01", end="2025-09-30")

# 技術指標
data["SMA_20"] = data["Close"].rolling(window=20).mean()
data["EMA_20"] = data["Close"].ewm(span=20, adjust=False).mean()

plt.figure(figsize=(12,6))
plt.plot(data["Close"], label="Close")
plt.plot(data["SMA_20"], label="SMA_20")
plt.plot(data["EMA_20"], label="EMA_20")
plt.legend()
plt.title(f"{symbol} 股價與技術指標")
plt.show()
