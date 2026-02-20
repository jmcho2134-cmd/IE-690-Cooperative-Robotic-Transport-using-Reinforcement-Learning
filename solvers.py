import numpy as np
import time
from environment import MattressEnv


def solve_value_iteration(env, gamma=0.9, theta=1e-5):
    """
    Solve the MDP using value iteration algorithm.
    
    Args:
        env: MattressEnv instance
        gamma: Discount factor
        theta: Convergence threshold
        
    Returns:
        Tuple (policy, V, iterations, time_taken)
    """
    start_time = time.time()
    
    # Build state space: all valid (x, y, orientation) combinations
    states = []
    state_to_idx = {}
    for x in range(100):
        for y in range(100):
            for orientation in [env.HORIZONTAL, env.VERTICAL]:
                state = (x, y, orientation)
                if not env._check_collision(state):
                    idx = len(states)
                    states.append(state)
                    state_to_idx[state] = idx
    
    n_states = len(states)
    n_actions = len(env.action_space)
    
    # Initialize value function
    V = np.zeros(n_states)
    
    # Build transition model: R[s, a] and T[s, a, s']
    R = np.zeros((n_states, n_actions))
    T = np.zeros((n_states, n_actions, n_states))
    
    for i, state in enumerate(states):
        x, y, orientation = state
        for action in env.action_space:
            # Calculate next state
            if action == env.ACTION_NORTH:
                next_state = (x, y - 1, orientation)
            elif action == env.ACTION_SOUTH:
                next_state = (x, y + 1, orientation)
            elif action == env.ACTION_EAST:
                next_state = (x + 1, y, orientation)
            elif action == env.ACTION_WEST:
                next_state = (x - 1, y, orientation)
            elif action == env.ACTION_ROTATE:
                new_orientation = env.VERTICAL if orientation == env.HORIZONTAL else env.HORIZONTAL
                next_state = (x, y, new_orientation)
            else:
                next_state = state
            
            # Check collision and get reward
            has_collided = env._check_collision(next_state)
            if has_collided:
                reward = env.WALL_PENALTY
                next_state = state  # Stay in current state
            else:
                reward, done = env._get_reward_and_done(next_state)
                if done:
                    # Terminal state - transition to itself with reward
                    if next_state in state_to_idx:
                        next_idx = state_to_idx[next_state]
                        T[i, action, next_idx] = 1.0
                    R[i, action] = reward
                    continue
            
            # Set transition probability and reward
            if next_state in state_to_idx:
                next_idx = state_to_idx[next_state]
                T[i, action, next_idx] = 1.0
            R[i, action] = reward
    
    # Value iteration
    iterations = 0
    while True:
        iterations += 1
        V_new = np.zeros(n_states)
        
        for i in range(n_states):
            # Bellman update
            q_values = np.zeros(n_actions)
            for a in range(n_actions):
                q_values[a] = R[i, a] + gamma * np.sum(T[i, a, :] * V)
            V_new[i] = np.max(q_values)
        
        # Check convergence
        if np.max(np.abs(V_new - V)) < theta:
            break
        V = V_new
    
    # Extract policy
    policy = np.zeros(n_states, dtype=int)
    for i in range(n_states):
        q_values = np.zeros(n_actions)
        for a in range(n_actions):
            q_values[a] = R[i, a] + gamma * np.sum(T[i, a, :] * V)
        policy[i] = np.argmax(q_values)
    
    time_taken = time.time() - start_time
    
    return (policy, V, iterations, time_taken)


def solve_policy_iteration(env, gamma=0.9):
    """
    Solve the MDP using policy iteration algorithm.
    
    Args:
        env: MattressEnv instance
        gamma: Discount factor
        
    Returns:
        Tuple (policy, V, iterations, time_taken)
    """
    start_time = time.time()
    
    # Build state space: all valid (x, y, orientation) combinations
    states = []
    state_to_idx = {}
    for x in range(100):
        for y in range(100):
            for orientation in [env.HORIZONTAL, env.VERTICAL]:
                state = (x, y, orientation)
                if not env._check_collision(state):
                    idx = len(states)
                    states.append(state)
                    state_to_idx[state] = idx
    
    n_states = len(states)
    n_actions = len(env.action_space)
    
    # Build transition model: R[s, a] and T[s, a, s']
    R = np.zeros((n_states, n_actions))
    T = np.zeros((n_states, n_actions, n_states))
    
    for i, state in enumerate(states):
        x, y, orientation = state
        for action in env.action_space:
            # Calculate next state
            if action == env.ACTION_NORTH:
                next_state = (x, y - 1, orientation)
            elif action == env.ACTION_SOUTH:
                next_state = (x, y + 1, orientation)
            elif action == env.ACTION_EAST:
                next_state = (x + 1, y, orientation)
            elif action == env.ACTION_WEST:
                next_state = (x - 1, y, orientation)
            elif action == env.ACTION_ROTATE:
                new_orientation = env.VERTICAL if orientation == env.HORIZONTAL else env.HORIZONTAL
                next_state = (x, y, new_orientation)
            else:
                next_state = state
            
            # Check collision and get reward
            has_collided = env._check_collision(next_state)
            if has_collided:
                reward = env.WALL_PENALTY
                next_state = state  # Stay in current state
            else:
                reward, done = env._get_reward_and_done(next_state)
                if done:
                    # Terminal state - transition to itself with reward
                    if next_state in state_to_idx:
                        next_idx = state_to_idx[next_state]
                        T[i, action, next_idx] = 1.0
                    R[i, action] = reward
                    continue
            
            # Set transition probability and reward
            if next_state in state_to_idx:
                next_idx = state_to_idx[next_state]
                T[i, action, next_idx] = 1.0
            R[i, action] = reward
    
    # Initialize random policy
    policy = np.random.randint(0, n_actions, size=n_states)
    
    iterations = 0
    while True:
        iterations += 1
        
        # Policy evaluation
        V = np.zeros(n_states)
        while True:
            V_new = np.zeros(n_states)
            for i in range(n_states):
                a = policy[i]
                V_new[i] = R[i, a] + gamma * np.sum(T[i, a, :] * V)
            if np.max(np.abs(V_new - V)) < 1e-10:
                break
            V = V_new
        
        # Policy improvement
        policy_stable = True
        for i in range(n_states):
            old_action = policy[i]
            q_values = np.zeros(n_actions)
            for a in range(n_actions):
                q_values[a] = R[i, a] + gamma * np.sum(T[i, a, :] * V)
            policy[i] = np.argmax(q_values)
            if policy[i] != old_action:
                policy_stable = False
        
        if policy_stable:
            break
    
    time_taken = time.time() - start_time
    
    return (policy, V, iterations, time_taken)


def solve_q_learning(env, episodes=5000, alpha=0.1, gamma=0.9, epsilon=0.1):
    """
    Solve the MDP using Q-learning algorithm.
    
    Args:
        env: MattressEnv instance
        episodes: Number of episodes to train
        alpha: Learning rate
        gamma: Discount factor
        epsilon: Exploration rate (epsilon-greedy)
        
    Returns:
        Tuple (Q_table, rewards_per_episode, time_taken)
    """
    start_time = time.time()
    
    # Build state space: all valid (x, y, orientation) combinations
    states = []
    state_to_idx = {}
    for x in range(100):
        for y in range(100):
            for orientation in [env.HORIZONTAL, env.VERTICAL]:
                state = (x, y, orientation)
                if not env._check_collision(state):
                    idx = len(states)
                    states.append(state)
                    state_to_idx[state] = idx
    
    n_states = len(states)
    n_actions = len(env.action_space)
    
    # Initialize Q-table
    Q_table = np.zeros((n_states, n_actions))
    
    rewards_per_episode = []
    
    for episode in range(episodes):
        # Reset environment
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            state_idx = state_to_idx[state]
            
            # Epsilon-greedy action selection
            if np.random.random() < epsilon:
                action = np.random.choice(env.action_space)
            else:
                action = np.argmax(Q_table[state_idx, :])
            
            # Take action
            next_state, reward, done = env.step(action)
            total_reward += reward
            
            # Update Q-table
            if next_state in state_to_idx:
                next_state_idx = state_to_idx[next_state]
                if done:
                    # Terminal state
                    Q_table[state_idx, action] += alpha * (reward - Q_table[state_idx, action])
                else:
                    Q_table[state_idx, action] += alpha * (reward + gamma * np.max(Q_table[next_state_idx, :]) - Q_table[state_idx, action])
            
            state = next_state
        
        rewards_per_episode.append(total_reward)
    
    time_taken = time.time() - start_time
    
    return (Q_table, rewards_per_episode, time_taken)
