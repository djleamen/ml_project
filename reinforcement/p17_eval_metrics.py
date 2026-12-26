'''
Reinforcement Learning Evaluation Metrics Example
From AI and Machine Learning Algorithms and Techniques by Microsoft on Coursera
'''

import matplotlib.pyplot as plt
import numpy as np

# Define the grid size and number of states
GRID_SIZE = 5
N_STATES = GRID_SIZE * GRID_SIZE

# Define the reward structure: -1 for all states, +10 for the goal, -10 for the pitfall
rewards = np.full((N_STATES,), -1)  # Default reward of -1
rewards[24] = 10  # Goal state at position 24 (bottom-right)
rewards[12] = -10  # Pitfall at position 12 (center)

# Define the number of actions (up, down, left, right)
N_ACTIONS = 4


def step(state, action):
    """Move one cell up, down, left or right; walls leave the agent in place."""
    row, col = divmod(state, GRID_SIZE)
    if action == 0:
        row = max(row - 1, 0)
    elif action == 1:
        row = min(row + 1, GRID_SIZE - 1)
    elif action == 2:
        col = max(col - 1, 0)
    else:
        col = min(col + 1, GRID_SIZE - 1)
    return row * GRID_SIZE + col


def random_start():
    """Pick a random starting state that doesn't already end the episode."""
    while True:
        state = np.random.randint(0, GRID_SIZE * GRID_SIZE)
        if state not in (24, 12):
            return state


def epsilon_greedy_action(Q_table, state, epsilon):
    """Select an action using the epsilon-greedy strategy."""
    # Epsilon-greedy strategy: with probability epsilon, take a random action (exploration)
    # otherwise take the action with the highest Q-value for the given state (exploitation)
    if np.random.rand() < epsilon:  # Exploration
        return np.random.randint(0, Q_table.shape[1])  # Random action
    else:  # Exploitation
        return np.argmax(Q_table[state])  # Action with the highest Q-value


ALPHA = 0.1  # Learning rate
GAMMA = 0.9  # Discount factor
EPSILON = 0.1  # Exploration rate for epsilon-greedy policy

# Initialize the Q-table
Q_table = np.zeros((N_STATES, N_ACTIONS))

# Training loop
for episode in range(1000):
    state = random_start()
    DONE = False
    while not DONE:
        action = epsilon_greedy_action(Q_table, state, EPSILON)
        next_state = step(state, action)
        reward = rewards[next_state]

        # Q-learning update rule
        Q_table[state, action] = Q_table[state, action] + ALPHA * \
            (reward + GAMMA *
             np.max(Q_table[next_state]) - Q_table[state, action])

        state = next_state
        if next_state == 24 or next_state == 12:  # End episode if goal or pitfall is reached
            DONE = True

# Evaluate the trained agent, logging every choice it makes
actions = []


def epsilon_greedy_action_with_logging(Q_table, state, epsilon):
    """Select an action using the epsilon-greedy strategy with action logging."""
    # Epsilon-greedy strategy: with probability epsilon, take a random action (exploration)
    # otherwise take the action with the highest Q-value for the given state (exploitation)
    if np.random.rand() < epsilon:  # Exploration
        actions.append('explore')
        return np.random.randint(0, Q_table.shape[1])  # Random action
    else:  # Exploitation
        actions.append('exploit')
        return np.argmax(Q_table[state])  # Action with the highest Q-value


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
        action = epsilon_greedy_action_with_logging(Q_table, state, EPSILON)
        state = step(state, action)
        TOTAL_REWARD += rewards[state]
        STEPS += 1
        if state == 24 or state == 12:
            DONE = True
    cumulative_rewards.append(TOTAL_REWARD)
    episode_lengths.append(STEPS)
    # Success means reaching the goal, however many steps it took
    if state == 24:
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
exploration_rate = actions.count('explore') / len(actions)

print(f"Success Rate: {success_rate:.1%}")
print(f"Mean Cumulative Reward: {np.mean(cumulative_rewards):.2f}")
print(f"Mean Episode Length: {np.mean(episode_lengths):.2f} steps")
print(f"Exploration Rate: {exploration_rate:.1%}")
