"""
功能：計算不同股票或指標間的相關性與共變異數矩陣
目的：找出市場中潛在的連動關係
步驟：
1. 載入多支股票的收盤價
2. 計算相關係數與共變異數
3. 可視化相關矩陣
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 模擬資料
data = {
    "Stock_A": [50, 52, 54, 55, 60, 62],
    "Stock_B": [30, 32, 31, 34, 36, 39],
    "Stock_C": [100, 98, 102, 105, 110, 112],
}
df = pd.DataFrame(data)

corr = df.corr()
print("📊 相關係數矩陣：\n", corr)

sns.heatmap(corr, annot=True, cmap="Blues")
plt.title("股票相關性矩陣")
plt.show()

"""
💡 操作結果示意：
Stock_A 與 Stock_B 高度相關，顏色接近深藍。
Stock_C 相關性低，代表獨立走勢。

📓 李大蝦筆記：
他驚訝地發現「漲跌有時是傳染的」——
市場之間有看不見的連動節奏。
"""
