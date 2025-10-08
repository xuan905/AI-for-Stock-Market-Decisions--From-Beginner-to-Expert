"""
檔案說明：
繪製 K 線圖 (OHLC)
劇情比喻：
K 線圖像天氣圖，李大蝦觀察股市晴雨變化，判斷趨勢方向
"""

import yfinance as yf
import mplfinance as mpf
import pandas as pd

symbol = "AAPL"
data = yf.download(symbol, start="2025-01-01", end="2025-09-30")

# 檢查是否為多層欄位（MultiIndex），如果是，取出單層
if isinstance(data.columns, pd.MultiIndex):
    data = data.xs(symbol, axis=1, level=1)

# 轉換欄位為 float，移除非數值或空值
data = data.astype(float).dropna()

# 確認資料結構
print(data.head())

# 繪製 K 線圖 + 交易量
mpf.plot(data, type='candle', volume=True, title=f"{symbol} K 線圖")

"""
操作結果示意：
K 線圖顯示每日開盤、收盤、最高、最低，底部附成交量
"""
