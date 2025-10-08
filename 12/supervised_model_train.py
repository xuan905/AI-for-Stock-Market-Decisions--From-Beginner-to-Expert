"""
檔名：supervised_model_train.py
功能：訓練監督學習模型預測漲跌
劇情比喻：
李大蝦從歷史經驗中學習，預測市場方向
操作結果示意：
列印模型準確率及前五筆預測
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from data_feature_integration import data

# 標籤：漲=1，跌=0
data['Target'] = (data['Return'] > 0).astype(int)

features = ['SMA5','SMA10','Return','Sentiment']
X = data[features]
y = data['Target']

# 分割訓練/測試集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# 訓練模型
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# 預測
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"模型準確率: {acc:.4f}")
print("前五筆預測與實際值:")
print(pd.DataFrame({'Pred': y_pred[:5], 'True': y_test[:5].values}))
