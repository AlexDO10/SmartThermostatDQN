# SmartThermostatDQN
Smart Thermostat Agent using Deep Q-Learning (DQN).
# Smart Thermostat Agent using Deep Q-Learning (DQN)

This project demonstrates a Deep Reinforcement Learning agent that learns to maintain a comfortable temperature in a simulated smart home environment.

## Objective

To train a Deep Q-Network (DQN) agent to control a heater (ON/OFF) and maintain indoor temperature close to 22°C despite changing external temperatures.

## How ?

- The agent observes the current temperature.
- It can take one of two actions:
  - 0 = Heater OFF
  - 1 = Heater ON
- The environment updates temperature based on the action and outside conditions.
- The agent receives a negative reward based on how far it is from the ideal temperature.
- Using DQN, it learns the optimal heating policy.

## 🏃 How to run

```bash
pip install tensorflow numpy matplotlib
python smart_thermostat_dqn.py
