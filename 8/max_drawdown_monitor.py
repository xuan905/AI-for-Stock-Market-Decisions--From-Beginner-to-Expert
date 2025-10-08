"""
檔名：max_drawdown_monitor.py
功能：計算最大回撤
劇情比喻：
監控海浪高度，避免被巨浪拍翻
"""

import numpy as np
import yfinance as yf
from rl_env_setup_real import RealStockEnv

data = yf.download("AAPL", period="3mo", interval="1d")
prices = data['Close'].values
env = RealStockEnv(prices, initial_cash=1000.0)

obs, _ = env.reset()
state = env.current_step
done = False
peak = env.cash
max_drawdown = 0.0

while not done:
    action = np.random.choice([0,1,2])
    next_obs, reward, done, _, _ = env.step(action)
    total_assets = env.cash + env.position * prices[state]
    if total_assets > peak:
        peak = total_assets
    drawdown = (peak - total_assets)/peak
    if drawdown > max_drawdown:
        max_drawdown = drawdown
    state = min(env.current_step, len(prices)-1)

print(f"最大回撤: {max_drawdown*100:.2f}%")
