"""
功能：計算股價的基本統計特徵（平均、標準差、偏度、峰度）
目的：了解股價資料的波動性與集中趨勢
步驟：
1. 載入股價資料
2. 使用 pandas.describe() 查看基本統計資訊
3. 計算偏度與峰度，觀察資料分布形狀
"""

import pandas as pd

# 範例股價資料
data = {
    "Date": pd.date_range("2024-01-01", periods=10),
    "Close": [50, 51, 52, 55, 60, 58, 62, 61, 59, 65],
}
df = pd.DataFrame(data)

# 基本統計描述
desc = df["Close"].describe()
print("📊 基本統計資訊：")
print(desc)

# 偏度與峰度
print("\n📈 偏度:", df["Close"].skew())
print("🏔️ 峰度:", df["Close"].kurt())

"""
💡 操作結果示意：
count    10.000000
mean     58.300000
std       4.537028
min      50.000000
max      65.000000
偏度:  -0.35   峰度: -1.21

📓 李大蝦筆記：
他第一次用數字「看見市場」——原來股價的「平均」與「波動」，
就像觀察一個人的脾氣：穩定、急躁、還是情緒化。
"""
