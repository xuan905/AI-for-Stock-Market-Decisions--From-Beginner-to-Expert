"""
檔名：online_data_feed.py
功能：模擬每日市場數據流，用於增量更新策略
劇情比喻：
李大蝦觀察市場動態，如交易員即時掌握新聞快訊與股價走勢
操作結果示意：
每日列印股價、日期與漲跌幅
"""

import yfinance as yf
import pandas as pd

# 取得最近三個月股價
data = yf.download("AAPL", period="3mo", interval="1d")
prices = data['Close'].squeeze()  # 轉成一維 Series
dates = prices.index

print("=== 模擬每日數據流 ===")
for i in range(len(prices)):
    pct_change = (prices[i] - prices[i-1])/prices[i-1] if i>0 else 0
    print(f"{dates[i].date()} | 收盤: {prices[i]:.2f} | 漲幅: {pct_change:.4f}")
