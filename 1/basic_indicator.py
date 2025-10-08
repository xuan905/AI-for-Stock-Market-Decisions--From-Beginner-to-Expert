"""
檔案說明：
計算簡單技術指標 (SMA, EMA)
劇情比喻：
像李大蝦的助手提供初步參考，給出簡單趨勢判斷
"""

import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

symbol = "AAPL"
data = yf.download(symbol, start="2025-01-01", end="2025-09-30")

# 計算 5 日與 10 日 SMA
data['SMA5'] = data['Close'].rolling(5).mean()
data['SMA10'] = data['Close'].rolling(10).mean()

plt.figure(figsize=(10,5))
plt.plot(data['Close'], label='Close')
plt.plot(data['SMA5'], label='SMA 5日')
plt.plot(data['SMA10'], label='SMA 10日')
plt.title(f"{symbol} 股價與簡單移動平均線")
plt.legend()
plt.grid(True)
plt.show()

"""
操作結果示意：
折線圖顯示股價及 5 日、10 日 SMA 線，幫助判斷短期趨勢
"""
