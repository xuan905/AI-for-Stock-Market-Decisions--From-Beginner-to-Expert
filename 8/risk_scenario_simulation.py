"""
檔名：risk_scenario_simulation.py
功能：模擬不同風險參數下的交易結果
劇情比喻：
AI 在模擬沙場中測試不同風險，找到最優方案
"""

import numpy as np
import yfinance as yf
from rl_env_setup_real import RealStockEnv

data = yf.download("AAPL", period="3mo", interval="1d")
prices = data['Close'].values

risk_params = [0.01, 0.03, 0.05]  # 不同止損比例

for rp in risk_params:
    env = RealStockEnv(prices, initial_cash=1000.0)
    obs, _ = env.reset()
    state = env.current_step
    done = False
    total_reward = 0.0

last_buy_price = None

while not done:
    if env.position == 1:
        change = (prices[state] - last_buy_price)/last_buy_price
        if change <= -rp:
            action = 0  # 止損
        elif change >= rp*1.5:
            action = 0  # 停利
        else:
            action = 1  # 持有
    else:
        action = 2
        last_buy_price = prices[state]  # 更新買入價格

    next_obs, reward, done, _, _ = env.step(action)
    state = min(env.current_step, len(prices)-1)


    print(f"止損比例 {rp*100:.0f}% | 總回報: {total_reward:.2f}")
