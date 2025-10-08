import numpy as np
import tensorflow as tf
from rl_env_setup_real import RealStockEnv

prices = np.linspace(100, 120, 50)
env = RealStockEnv(prices)

n_actions = env.action_space.n
model = tf.keras.Sequential([
    tf.keras.layers.Dense(32, activation='relu', input_shape=(1,)),
    tf.keras.layers.Dense(n_actions, activation='softmax')
])
optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)

episodes = 10
gamma = 0.95

for ep in range(episodes):
    obs, _ = env.reset()
    state = np.array([[obs[0]]], dtype=np.float32)  # 注意 shape (1,1)
    done = False
    rewards = []
    actions = []
    states = []

    while not done:
        probs = model(state)
        probs = probs.numpy()[0]
        action = np.random.choice(n_actions, p=probs)
        next_obs, reward, done, _, _ = env.step(action)

        rewards.append(reward)
        actions.append(action)
        states.append(state)

        state = np.array([[next_obs[0]]], dtype=np.float32)

    # 計算折扣回報
    G = np.zeros_like(rewards, dtype=np.float32)
    running_add = 0
    for t in reversed(range(len(rewards))):
        running_add = running_add * gamma + rewards[t]
        G[t] = running_add

    states = np.vstack(states).astype(np.float32)  # shape (steps,1)
    actions = np.array(actions, dtype=np.int32)    # shape (steps,)

    with tf.GradientTape() as tape:
        logits = model(states)
        # sparse_categorical_crossentropy 接受 tensor
        neg_log_prob = tf.keras.losses.sparse_categorical_crossentropy(
            actions, logits
        )
        loss = tf.reduce_mean(neg_log_prob * G)

    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    print(f"回合 {ep+1} 總收益: {sum(rewards):.2f}")
