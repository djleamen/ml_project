'''
Q-Learning and Policy Gradient Implementation in a Grid Environment
From AI and Machine Learning Algorithms and Techniques by Microsoft on Coursera
'''

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import keras

# Define the grid size and actions
GRID_SIZE = 5
N_ACTIONS = 4  # Actions: up, down, left, right

# Initialize the Q-table with zeros
Q_table = np.zeros((GRID_SIZE * GRID_SIZE, N_ACTIONS))
ALPHA = 0.1  # Learning rate
GAMMA = 0.9  # Discount factor for future rewards
EPSILON = 0.1  # Exploration rate for epsilon-greedy policy

# Reward matrix for the grid environment
rewards = np.full((GRID_SIZE * GRID_SIZE,), -1)  # -1 for every state
rewards[24] = 10  # Goal state
rewards[12] = -10  # Pitfall state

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
    """Epsilon-greedy action selection."""
    if np.random.uniform(0, 1) < epsilon:
        return np.random.randint(0, N_ACTIONS)  # Explore: random action
    else:
        # Exploit: action with highest Q-value
        return np.argmax(Q_table[state])


# Track rewards for Q-learning
rewards_q_learning = []

for episode in range(1000):
    # Start in a random state
    state = random_start()
    DONE = False
    EPISODE_REWARD = 0
    while not DONE:
        action = epsilon_greedy_action(Q_table, state, EPSILON)
        next_state = step(state, action)
        reward = rewards[next_state]
        EPISODE_REWARD += reward

        # Update Q-value using Bellman equation (the goal and pitfall end the
        # episode, so their Q-values stay 0)
        Q_table[state, action] = Q_table[state, action] + ALPHA * \
            (reward + GAMMA *
             np.max(Q_table[next_state]) - Q_table[state, action])

        state = next_state
        if next_state == 24 or next_state == 12:
            DONE = True

    rewards_q_learning.append(EPISODE_REWARD)

# Define the policy network
MAX_STEPS = 100  # Longest policy gradient episode
N_STATES = GRID_SIZE * GRID_SIZE  # Number of states in the grid

model = keras.Sequential([
    keras.layers.Dense(24, activation='relu', input_shape=(N_STATES,)),
    # Output action probabilities
    keras.layers.Dense(N_ACTIONS, activation='softmax')
])

# Optimizer for policy network updates
optimizer = keras.optimizers.Adam(learning_rate=0.01)

def get_action(state):
    """Select action using the policy network."""
    state_input = tf.one_hot([state], N_STATES)
    action_probs = model(state_input)
    action = tf.random.categorical(tf.math.log(action_probs), 1)[0, 0]
    return int(action.numpy())


def compute_cumulative_rewards(rewards, gamma=0.99):
    """Compute cumulative rewards for policy gradient."""
    # float32: zeros_like on the integer rewards truncated every discounted
    # return, and TensorFlow cannot multiply float32 log-probs by int64 anyway
    cumulative_rewards = np.zeros(len(rewards), dtype=np.float32)
    running_add = 0
    for t in reversed(range(len(rewards))):
        running_add = running_add * gamma + rewards[t]
        cumulative_rewards[t] = running_add
    return cumulative_rewards

def update_policy(states, actions, rewards):
    """Update the policy network using policy gradient."""
    cumulative_rewards = compute_cumulative_rewards(rewards)

    with tf.GradientTape() as tape:
        # Convert states to one-hot encoding
        state_inputs = tf.one_hot(states, N_STATES)
        action_probs = model(state_inputs)
        # Mask for selected actions
        action_masks = tf.one_hot(actions, N_ACTIONS)
        log_probs = tf.reduce_sum(
            action_masks * tf.math.log(action_probs), axis=1)

        # Policy loss is the negative log-probability of the action times the cumulative reward
        loss = -tf.reduce_mean(log_probs * cumulative_rewards)

    # Apply gradients to update the policy network
    grads = tape.gradient(loss, model.trainable_variables)
    if grads is not None:
        optimizer.apply_gradients(zip(grads, model.trainable_variables))


# Simulation loop
rewards_policy_gradients = []

for episode in range(1000):
    state = random_start()  # Start in a random state
    DONE = False
    EPISODE_REWARD = 0
    # This episode's trajectory, used for one policy update at its end
    states = []
    actions = []
    episode_rewards = []
    while not DONE:
        action = get_action(state)  # Use the provided function
        next_state = step(state, action)
        reward = rewards[next_state]
        EPISODE_REWARD += reward

        # Store the state-action-reward trajectory
        states.append(state)
        actions.append(action)
        episode_rewards.append(reward)

        state = next_state
        # An untrained policy can wander for a very long time, so cap episodes
        if next_state in {24, 12} or len(states) >= MAX_STEPS:
            DONE = True

    # REINFORCE: nudge the policy towards actions that led to higher returns
    update_policy(states, actions, episode_rewards)
    rewards_policy_gradients.append(EPISODE_REWARD)

# Example code to visualize rewards over episodes
def moving_average(data, window=50):
    """Smooth a noisy reward curve."""
    return np.convolve(data, np.ones(window) / window, 'valid')


print(f"Mean reward over the last 100 episodes: "
      f"Q-Learning {np.mean(rewards_q_learning[-100:]):.1f}, "
      f"Policy Gradients {np.mean(rewards_policy_gradients[-100:]):.1f}")

plt.plot(moving_average(rewards_q_learning), label='Q-Learning')
plt.plot(moving_average(rewards_policy_gradients), label='Policy Gradients')
plt.title('Learning to Reach the Goal in a 5x5 Grid')
plt.xlabel('Episodes')
plt.ylabel('Cumulative Reward (50-episode average)')
plt.legend()
plt.show()
