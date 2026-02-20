import numpy as np
from environment import MattressEnv
from solvers import solve_value_iteration, solve_policy_iteration, solve_q_learning
from visualization import plot_paths, plot_performance


def build_state_mapping(env):
    """
    Build state space mapping for policy/Q-table lookup.
    
    Returns:
        Tuple (states list, state_to_idx dictionary)
    """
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
    return states, state_to_idx


def get_path_from_policy(env, policy):
    """
    Follow the policy from start to goal and return the path.
    
    Args:
        env: MattressEnv instance
        policy: Policy array mapping state indices to actions
        
    Returns:
        Tuple (path list of states, total_reward)
    """
    states, state_to_idx = build_state_mapping(env)
    
    env.reset()
    path = [env.state]
    total_reward = 0
    max_steps = 10000  # Prevent infinite loops
    steps = 0
    
    while steps < max_steps:
        current_state = env.state
        if (current_state[0], current_state[1]) == env.goal_pos:
            break
        
        if current_state not in state_to_idx:
            # Invalid state, break
            break
        
        state_idx = state_to_idx[current_state]
        action = policy[state_idx]
        
        next_state, reward, done = env.step(action)
        total_reward += reward
        path.append(next_state)
        
        if done:
            break
        
        steps += 1
    
    return path, total_reward


def get_path_from_q_table(env, Q_table):
    """
    Follow the greedy policy from Q-table from start to goal and return the path.
    
    Args:
        env: MattressEnv instance
        Q_table: Q-table array of shape (n_states, n_actions)
        
    Returns:
        Tuple (path list of states, total_reward)
    """
    states, state_to_idx = build_state_mapping(env)
    
    env.reset()
    path = [env.state]
    total_reward = 0
    max_steps = 10000  # Prevent infinite loops
    steps = 0
    
    while steps < max_steps:
        current_state = env.state
        if (current_state[0], current_state[1]) == env.goal_pos:
            break
        
        if current_state not in state_to_idx:
            # Invalid state, break
            break
        
        state_idx = state_to_idx[current_state]
        action = np.argmax(Q_table[state_idx, :])
        
        next_state, reward, done = env.step(action)
        total_reward += reward
        path.append(next_state)
        
        if done:
            break
        
        steps += 1
    
    return path, total_reward


if __name__ == "__main__":
    # Initialize environment
    env = MattressEnv()
    
    # Run all three solvers
    print("Running Value Iteration...")
    vi_results = solve_value_iteration(env)
    vi_policy, vi_V, vi_iterations, vi_time = vi_results
    
    print("Running Policy Iteration...")
    pi_results = solve_policy_iteration(env)
    pi_policy, pi_V, pi_iterations, pi_time = pi_results
    
    print("Running Q-Learning...")
    ql_results = solve_q_learning(env, episodes=5000, alpha=0.1, gamma=0.9, epsilon=0.1)
    ql_Q_table, ql_rewards_per_episode, ql_time = ql_results
    
    # Get paths for all algorithms
    print("\nExtracting paths...")
    vi_path, vi_total_reward = get_path_from_policy(env, vi_policy)
    pi_path, pi_total_reward = get_path_from_policy(env, pi_policy)
    ql_path, ql_total_reward = get_path_from_q_table(env, ql_Q_table)
    
    # Print summary table
    print("\n" + "="*80)
    print("SOLVER COMPARISON SUMMARY")
    print("="*80)
    print(f"{'Algorithm':<20} {'Time (s)':<15} {'Total Reward':<15} {'Path Length':<15}")
    print("-"*80)
    print(f"{'Value Iteration':<20} {vi_time:<15.4f} {vi_total_reward:<15.1f} {len(vi_path):<15}")
    print(f"{'Policy Iteration':<20} {pi_time:<15.4f} {pi_total_reward:<15.1f} {len(pi_path):<15}")
    print(f"{'Q-Learning':<20} {ql_time:<15.4f} {ql_total_reward:<15.1f} {len(ql_path):<15}")
    print("="*80)
    
    # Store all paths and results in dictionaries for visualization
    paths = {
        'value_iteration': vi_path,
        'policy_iteration': pi_path,
        'q_learning': ql_path
    }
    
    algorithm_results = {
        'value_iteration': {
            'policy': vi_policy,
            'V': vi_V,
            'iterations': vi_iterations,
            'time_taken': vi_time,
            'path': vi_path,
            'total_reward': vi_total_reward
        },
        'policy_iteration': {
            'policy': pi_policy,
            'V': pi_V,
            'iterations': pi_iterations,
            'time_taken': pi_time,
            'path': pi_path,
            'total_reward': pi_total_reward
        },
        'q_learning': {
            'Q_table': ql_Q_table,
            'rewards_per_episode': ql_rewards_per_episode,
            'time_taken': ql_time,
            'path': ql_path,
            'total_reward': ql_total_reward
        }
    }
    
    print("\nResults stored in 'paths' and 'algorithm_results' dictionaries for visualization.")
    
    # Create visualizations
    print("\nCreating path visualization...")
    plot_paths(env, {
        'VI': vi_path,
        'PI': pi_path,
        'Q-Learning': ql_path
    })
    
    print("Creating performance visualization...")
    plot_performance(algorithm_results)
