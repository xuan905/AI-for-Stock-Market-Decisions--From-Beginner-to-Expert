"""
檔案說明：
繪製股價走勢圖，觀察趨勢
劇情比喻：
李大蝦像站在城市高樓，觀察人潮與熱點，判斷市場熱度
"""

import matplotlib.pyplot as plt
import yfinance as yf

symbol = "AAPL"
data = yf.download(symbol, start="2025-01-01", end="2025-09-30")

plt.figure(figsize=(10,5))
plt.plot(data['Close'], label='Close Price')
plt.title(f'{symbol} 股價走勢圖')
plt.xlabel('日期')
plt.ylabel('收盤價')
plt.legend()
plt.grid(True)
plt.show()

"""
操作結果示意：
一條隨日期變化的折線圖，清楚顯示股價上升與下降趨勢
"""
