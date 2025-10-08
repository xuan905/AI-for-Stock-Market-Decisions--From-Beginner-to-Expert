"""
【檔案名稱】ml_stock_model_comparison.py
【功能說明】
比較兩種模型 (線性回歸 vs 決策樹)，
以 R² 與 MAE 選出最佳表現者。

【操作結果示意】
Linear Regression → R²=0.91, MAE=1.1  
Decision Tree → R²=0.94, MAE=0.8  
✅ 最佳模型：Decision Tree

【劇情比喻】
李大蝦像是在挑交易策略：
線性回歸規律穩定，決策樹靈活敏銳。
他學會：AI 模型也有性格，要懂得取長補短。
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

np.random.seed(42)
prices = np.cumsum(np.random.randn(80) * 2 + 150)
X, y = [], []
window = 5
for i in range(len(prices) - window):
    X.append(prices[i:i+window])
    y.append(prices[i+window])
X, y = np.array(X), np.array(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"\n{name}")
    print("R²:", round(r2_score(y_test, y_pred), 3))
    print("MAE:", round(mean_absolute_error(y_test, y_pred), 3))
