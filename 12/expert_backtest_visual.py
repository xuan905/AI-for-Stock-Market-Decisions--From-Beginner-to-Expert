"""
檔名：data_feature_integration.py
功能：整合技術指標、基本面與新聞情緒數據，生成統一資料集
劇情比喻：
李大蝦整理市場情報，形成完整資料庫，準備做決策
操作結果示意：
顯示前五筆整理後的特徵資料
"""

import yfinance as yf
import pandas as pd
import numpy as np

# 1️⃣ 抓取歷史股價
ticker = "AAPL"
data = yf.download(ticker, period="6mo", interval="1d")
data = data[['Open','High','Low','Close','Volume']]

# 2️⃣ 計算技術指標 (簡單移動平均)
data['SMA5'] = data['Close'].rolling(5).mean()
data['SMA10'] = data['Close'].rolling(10).mean()
data['Return'] = data['Close'].pct_change()

# 3️⃣ 模擬新聞情緒 (隨機)
np.random.seed(42)
data['Sentiment'] = np.random.uniform(-1, 1, len(data))

# 4️⃣ 清理 NaN
data = data.dropna()

# 5️⃣ 顯示前五筆
print("=== 整合後資料前五筆 ===")
print(data.head())
