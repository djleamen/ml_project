'''
Reinforcement Learning Evaluation Metrics Example
From AI and Machine Learning Algorithms and Techniques by Microsoft on Coursera
'''

import matplotlib.pyplot as plt
import numpy as np

from grid_world import (
    EPSILON, GOAL, PITFALL, epsilon_greedy_action, random_start, rewards, step, train_q_learning)

Q_table, _ = train_q_learning()

# Evaluate the trained agent, counting how often it explores
EXPLORED = 0

# One set of evaluation episodes gives every metric
cumulative_rewards = []
episode_lengths = []
SUCCESS_COUNT = 0
for episode in range(1000):
    TOTAL_REWARD = 0
    STEPS = 0
    state = random_start()
    DONE = False
    while not DONE:
        action, was_random = epsilon_greedy_action(Q_table, state, EPSILON)
        EXPLORED += was_random
        state = step(state, action)
        TOTAL_REWARD += rewards[state]
        STEPS += 1
        if state in (GOAL, PITFALL):
            DONE = True
    cumulative_rewards.append(TOTAL_REWARD)
    episode_lengths.append(STEPS)
    # Success means reaching the goal, however many steps it took
    if state == GOAL:
        SUCCESS_COUNT += 1

# Plot the cumulative rewards over episodes
plt.plot(cumulative_rewards)
plt.xlabel('Episodes')
plt.ylabel('Cumulative Reward')
plt.title('Cumulative Reward Over Episodes')
plt.show()

# Calculate success rate
success_rate = SUCCESS_COUNT / len(cumulative_rewards)

# Share of all actions that were exploratory (close to EPSILON)
exploration_rate = EXPLORED / sum(episode_lengths)

print(f"Success Rate: {success_rate:.1%}")
print(f"Mean Cumulative Reward: {np.mean(cumulative_rewards):.2f}")
print(f"Mean Episode Length: {np.mean(episode_lengths):.2f} steps")
print(f"Exploration Rate: {exploration_rate:.1%}")
