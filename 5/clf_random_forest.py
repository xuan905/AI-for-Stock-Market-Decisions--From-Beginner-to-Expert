"""
功能：使用隨機森林進行股市方向預測
概念：多樹投票分類，提升穩定性與準確度
劇情比喻：李大蝦召集十位市場專家（決策樹）共同投票。
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 模擬技術指標
np.random.seed(42)
df = pd.DataFrame({
    "rsi": np.random.randn(200),
    "macd": np.random.randn(200),
    "volume": np.random.randn(200),
    "label": np.random.randint(0, 2, 200)
})

X = df[["rsi", "macd", "volume"]]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)

print(f"🌲 模型準確率：{acc:.2f}")
