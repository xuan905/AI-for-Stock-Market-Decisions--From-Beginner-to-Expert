"""
檔名：multi_factor_decision.py
功能：將監督學習與 RL 信號綜合，生成最終交易決策
劇情比喻：
李大蝦綜合各策略做最終判斷，如專家委員會
操作結果示意：
列印前20筆最終決策信號
"""

import numpy as np
from data_feature_integration import data
from supervised_model_train import clf
from rl_strategy_enhancement import q_table

from rl_env_setup_real import RealStockEnv

prices = data['Close'].values
env = RealStockEnv(prices, initial_cash=1000.0)

n_states = len(prices)
action_map = {0:'賣',1:'持有',2:'買'}
final_actions = []

obs, _ = env.reset()
state = env.current_step
done = False

while not done:
    # 監督學習預測
    features = np.array([data.iloc[state][['SMA5','SMA10','Return','Sentiment']]])
    pred = clf.predict(features)[0]

    # RL 行動
    rl_action = np.argmax(q_table[state]) if state < q_table.shape[0] else 1

    # 綜合決策 (簡單加權)
    if pred == 1 and rl_action == 2:
        action = 2  # 買
    elif pred == 0 and rl_action == 0:
        action = 0  # 賣
    else:
        action = 1  # 持有

    next_obs, reward, done, _, _ = env.step(action)
    final_actions.append(action)
    state = min(env.current_step, n_states-1)

print("前20筆最終決策:")
for i,a in enumerate(final_actions[:20]):
    print(f"{i+1}: {action_map[a]}")
