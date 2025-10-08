"""
功能：使用 Logistic Regression 預測明日漲跌機率
概念：二元分類的機率模型，輸出上漲機率
劇情比喻：AI 分析師冷靜推論：「明日上漲機率 62%。」
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 模擬資料
np.random.seed(42)
df = pd.DataFrame({
    "ma5": np.random.randn(100),
    "ma10": np.random.randn(100),
    "volume": np.random.randn(100),
    "label": np.random.randint(0, 2, 100)
})

X = df[["ma5", "ma10", "volume"]]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)

print(f"📈 模型準確率：{acc:.2f}")
print(f"📊 上漲機率預測（前5筆）：\n{model.predict_proba(X_test)[:5]}")
