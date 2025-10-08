"""
檔名：factor_data_preparation.py
功能：整理技術面、基本面與新聞情緒數據
劇情比喻：
李大蝦整理各種資料，準備做決策
"""

import yfinance as yf
import pandas as pd
import numpy as np

# 抓取股價資料
data = yf.download("AAPL", period="6mo", interval="1d")
prices = data['Close']  # 一維 Series
print(f"📈 已取得 {len(prices)} 筆收盤價資料")

# 技術因子：5日漲跌幅
tech_factor = prices.pct_change(5).fillna(0)

# 基本面因子：隨機模擬
basic_factor = pd.Series(np.random.rand(len(prices)), index=prices.index)

# 情緒因子：隨機模擬
sentiment_factor = pd.Series(np.random.uniform(-1,1,len(prices)), index=prices.index)

print("=== 技術因子前5筆 ===")
print(tech_factor.head())
print("=== 基本面因子前5筆 ===")
print(basic_factor.head())
print("=== 情緒因子前5筆 ===")
print(sentiment_factor.head())
