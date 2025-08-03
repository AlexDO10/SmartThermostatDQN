import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt
import random
from collections import deque

# -------------------------------
# Simulated Environment
# -------------------------------

class TemperatureEnv:
    def __init__(self):
        self.min_temp = 15
        self.max_temp = 30
        self.target_temp = 22
        self.reset()

    def reset(self):
        self.temp = np.random.randint(18, 26)
        return np.array([self.temp], dtype=np.float32)

    def step(self, action):
        external_temp = 18 + 4 * np.sin(np.random.rand() * 2 * np.pi)
        if action == 1:
            self.temp += 1
        else:
            self.temp += (external_temp - self.temp) * 0.05
        self.temp = np.clip(self.temp, self.min_temp, self.max_temp)
        reward = -abs(self.temp - self.target_temp)
        return np.array([self.temp], dtype=np.float32), reward, False  # No terminal state


# -------------------------------
# DQN Agent
# -------------------------------

class DQNAgent:
    def __init__(self):
        self.state_size = 1
        self.action_size = 2  # [OFF, ON]
        self.memory = deque(maxlen=2000)
        self.gamma = 0.95    # discount
        self.epsilon = 1.0   # exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.model = self._build_model()

    def _build_model(self):
        model = Sequential([
            Dense(24, input_shape=(self.state_size,), activation='relu'),
            Dense(24, activation='relu'),
            Dense(self.action_size, activation='linear')
        ])
        model.compile(loss='mse', optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate))
        return model

    def remember(self, state, action, reward, next_state):
        self.memory.append((state, action, reward, next_state))

    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        q_values = self.model.predict(np.expand_dims(state, axis=0), verbose=0)
        return np.argmax(q_values[0])

    def replay(self, batch_size):
        minibatch = random.sample(self.memory, batch_size)
        for state, action, reward, next_state in minibatch:
            target = reward + self.gamma * np.amax(self.model.predict(np.expand_dims(next_state, axis=0), verbose=0)[0])
            target_f = self.model.predict(np.expand_dims(state, axis=0), verbose=0)
            target_f[0][action] = target
            self.model.fit(np.expand_dims(state, axis=0), target_f, epochs=1, verbose=0)

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


# -------------------------------
# Training Loop
# -------------------------------

env = TemperatureEnv()
agent = DQNAgent()
episodes = 3000
batch_size = 32
reward_history = []

for e in range(episodes):
    state = env.reset()
    total_reward = 0

    for time in range(100):
        action = agent.act(state)
        next_state, reward, done = env.step(action)
        agent.remember(state, action, reward, next_state)
        state = next_state
        total_reward += reward

    if len(agent.memory) > batch_size:
        agent.replay(batch_size)

    reward_history.append(total_reward)
    if (e + 1) % 100 == 0:
        print(f"Episode {e+1}/{episodes}, Reward: {total_reward:.2f}, Epsilon: {agent.epsilon:.4f}")

# -------------------------------
# Plot Learning Curve
# -------------------------------

plt.plot(reward_history)
plt.title("Learning Progress")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.grid()
plt.show()
