"""
檔名：policy_gradient_agent_real.py
功能：使用 Policy Gradient 訓練 Agent
劇情比喻：
AI 根據收益調整動作機率，逐步學會股市節奏
"""

import numpy as np
import tensorflow as tf
from rl_env_setup_real import RealStockEnv, prices
from tensorflow.keras import layers

env = RealStockEnv(prices)
obs_dim = env.observation_space.shape[0]
n_actions = env.action_space.n

model = tf.keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=(obs_dim,)),
    layers.Dense(n_actions, activation='softmax')
])
optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)

def sample_action(prob):
    return np.random.choice(n_actions, p=prob)

episodes = 50
for ep in range(episodes):
    obs, _ = env.reset()
    done = False
    rewards, actions, states = [], [], []

    while not done:
        state = obs.reshape(1,-1)
        prob = model(state).numpy().flatten()
        action = sample_action(prob)

        next_obs, reward, done, _, _ = env.step(action)

        rewards.append(float(reward))
        actions.append(action)
        states.append(state)

        obs = next_obs

    # Policy Gradient 更新
    states_tensor = tf.convert_to_tensor(np.vstack(states), dtype=tf.float32)
    actions_tensor = tf.convert_to_tensor(actions, dtype=tf.int32)
    rewards_tensor = tf.convert_to_tensor(rewards, dtype=tf.float32)

    with tf.GradientTape() as tape:
        logits = model(states_tensor)
        neg_log_prob = tf.keras.losses.sparse_categorical_crossentropy(actions_tensor, logits)
        loss = tf.reduce_mean(neg_log_prob * rewards_tensor)

    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

    print(f"第 {ep+1:3d} 回合訓練完成，總回報: {float(np.sum(rewards_tensor)):.2f}")

print("🏁 Policy Gradient 模型訓練完成")
