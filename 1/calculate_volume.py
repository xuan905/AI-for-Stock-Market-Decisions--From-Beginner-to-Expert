"""
檔案說明：
計算交易量與成交額
劇情比喻：
交易量就像商場人潮，成交額像顧客花費力度，李大蝦感受市場活躍程度
"""

import yfinance as yf

symbol = "AAPL"
data = yf.download(symbol, start="2025-01-01", end="2025-09-30")

# 計算日均交易量
# 確保是單一股票的平均交易量
average_volume = data['Volume'].mean()

# 使用 float() 轉換確保能格式化
print(f"{symbol} 平均交易量: {float(average_volume):.0f}")

"""
操作結果示意：
AAPL 平均交易量: 48,500,000
"""
