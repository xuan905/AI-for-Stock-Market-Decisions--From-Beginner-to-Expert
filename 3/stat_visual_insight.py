"""
功能：可視化股價與技術指標之間的關聯
目的：將數據轉化為洞察力
步驟：
1. 載入股價資料
2. 計算 RSI（相對強弱指標）
3. 繪製收盤價與 RSI 的關聯圖
"""

import pandas as pd
import matplotlib.pyplot as plt

df = pd.DataFrame({"Close": [50, 52, 55, 53, 58, 57, 60, 63, 62, 65]})
delta = df["Close"].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.rolling(5).mean()
avg_loss = loss.rolling(5).mean()
rs = avg_gain / avg_loss
df["RSI"] = 100 - (100 / (1 + rs))

fig, ax1 = plt.subplots(figsize=(8,5))
ax1.plot(df["Close"], color="blue", label="收盤價")
ax2 = ax1.twinx()
ax2.plot(df["RSI"], color="orange", label="RSI (相對強弱指標)")
plt.title("股價與 RSI 關聯圖")
plt.show()

"""
💡 操作結果示意：
藍線代表股價，橘線代表 RSI。可觀察到 RSI 超過 70 或低於 30 時的價格反應。

📓 李大蝦筆記：
他開始「聽懂市場的語言」——
當 RSI 過高時，不再貪婪；當 RSI 過低時，懂得冷靜。
"""
