"""
檔案說明：
抓取歷史股價資料，建立基礎資料庫
劇情比喻：
李大蝦像偵探收集城市市場線索，蒐集每家店（股票）的交易資訊
"""

import yfinance as yf

# 選擇股票代號與時間範圍
symbol = "AAPL"
data = yf.download(symbol, start="2025-01-01", end="2025-09-30")

# 顯示前五筆資料
print(data.head())

"""
操作結果示意：
              Open   High    Low  Close    Adj Close   Volume
Date
2025-01-02  150.0  152.0  149.0  151.0   151.0       50000000
2025-01-03  151.5  153.0  150.5  152.0   152.0       48000000
...
"""
