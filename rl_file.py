# rl_file.py
import numpy as np

# Actions the agent can take: Up, Down, Left, Right.
# (row_change, column_change)
actions = [(-1, 0), # Up
           (1, 0),   # Down
           (0, -1),  # Left
           (0, 1)]   # Right

class QLearningAgent:
    def __init__(self, maze, learning_rate=0.1, discount_factor=0.9, exploration_start=1.0, exploration_end=0.01, num_episodes=100):
        # Initialize the Q-learning agent with a Q-table containing all zeros
        self.q_table = np.zeros((maze.maze_height, maze.maze_width, 4)) # 4 actions
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_start = exploration_start
        self.exploration_end = exploration_end
        self.num_episodes = num_episodes

    def get_exploration_rate(self, current_episode):
        # Calculate the current exploration rate
        exploration_rate = self.exploration_start * (self.exploration_end / self.exploration_start) ** (current_episode / self.num_episodes)
        return exploration_rate

    def get_action(self, state, current_episode):
        exploration_rate = self.get_exploration_rate(current_episode)
        # Select an action: explore or exploit
        if np.random.rand() < exploration_rate:
            return np.random.randint(4) # Explore: random action
        else:
            return np.argmax(self.q_table[state]) # Exploit: best action from Q-table

    def update_q_table(self, state, action, next_state, reward):
        # Find the best next action
        best_next_action = np.argmax(self.q_table[next_state])
        
        # Get the current Q-value
        current_q_value = self.q_table[state][action]

        # Q-value update formula
        new_q_value = current_q_value + self.learning_rate * (reward + self.discount_factor * self.q_table[next_state][best_next_action] - current_q_value)

        # Update the Q-table
        self.q_table[state][action] = new_q_value