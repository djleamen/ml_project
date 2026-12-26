"""The 5x5 grid world and Q-learning agent shared by p16 and p17."""

import numpy as np

GRID_SIZE = 5
N_STATES = GRID_SIZE * GRID_SIZE
N_ACTIONS = 4  # Actions: up, down, left, right
GOAL = 24  # Bottom-right
PITFALL = 12  # Center

ALPHA = 0.1  # Learning rate
GAMMA = 0.9  # Discount factor for future rewards
EPSILON = 0.1  # Exploration rate for epsilon-greedy policy

# Reward for entering each state
rewards = np.full((N_STATES,), -1)
rewards[GOAL] = 10
rewards[PITFALL] = -10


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
        state = np.random.randint(0, N_STATES)
        if state not in (GOAL, PITFALL):
            return state


def epsilon_greedy_action(Q_table, state, epsilon):
    """Return an action and whether it was exploratory (random)."""
    if np.random.rand() < epsilon:
        return np.random.randint(0, N_ACTIONS), True
    # Exploit: action with highest Q-value
    return np.argmax(Q_table[state]), False


def train_q_learning(episodes=1000):
    """Learn a Q-table; returns it with the total reward of every episode."""
    Q_table = np.zeros((N_STATES, N_ACTIONS))
    episode_rewards = []
    for _ in range(episodes):
        state = random_start()
        total = 0
        while state not in (GOAL, PITFALL):
            action, _ = epsilon_greedy_action(Q_table, state, EPSILON)
            next_state = step(state, action)
            reward = rewards[next_state]
            total += reward

            # Bellman update (the goal and pitfall end the episode, so their
            # Q-values stay 0)
            Q_table[state, action] += ALPHA * (
                reward + GAMMA * np.max(Q_table[next_state]) - Q_table[state, action])
            state = next_state
        episode_rewards.append(total)
    return Q_table, episode_rewards
