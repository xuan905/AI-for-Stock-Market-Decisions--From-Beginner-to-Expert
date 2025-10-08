"""
功能：計算移動平均與移動標準差，用於觀察市場穩定性
目的：了解短期波動與趨勢強弱
步驟：
1. 計算移動平均（SMA）
2. 計算移動標準差（Volatility）
3. 可視化結果
"""

import pandas as pd
import matplotlib.pyplot as plt

df = pd.DataFrame({
    "Close": [50, 52, 54, 53, 55, 57, 59, 58, 60, 63]
})

df["SMA_3"] = df["Close"].rolling(3).mean()
df["Volatility_3"] = df["Close"].rolling(3).std()

print(df[["Close", "SMA_3", "Volatility_3"]])

plt.plot(df["Close"], label="Close")
plt.plot(df["SMA_3"], label="3日移動平均")
plt.fill_between(df.index, df["SMA_3"] - df["Volatility_3"], df["SMA_3"] + df["Volatility_3"], alpha=0.2)
plt.legend()
plt.title("移動平均與波動範圍")
plt.show()

"""
💡 操作結果示意：
圖上顯示收盤價曲線（藍）、SMA（橘）、波動區間（陰影）。

📓 李大蝦筆記：
市場像心電圖，有節奏、有起伏——
穩定時心跳平穩，波動時則暗示情緒波濤。
"""
