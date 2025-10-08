"""
功能：繪製收盤價分布圖，觀察股價的集中與離散情況
目的：判斷股價變動是否屬於正常分布或極端波動
步驟：
1. 載入資料
2. 使用 matplotlib 繪製直方圖與密度曲線
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("stock_data.csv") if False else pd.DataFrame({
    "Close": [100, 102, 101, 103, 104, 108, 107, 112, 115, 120]
})

plt.figure(figsize=(7,4))
sns.histplot(df["Close"], kde=True, bins=6)
plt.title("收盤價分布圖")
plt.xlabel("收盤價")
plt.ylabel("出現次數")
plt.show()

"""
💡 操作結果示意：
圖表顯示一條帶有平滑曲線的直方圖，可觀察價格是否偏向高價或低價區。

📓 李大蝦筆記：
他終於理解市場的「情緒輪廓」——
分布偏右時，多頭興奮；偏左時，空頭佔優。
"""
