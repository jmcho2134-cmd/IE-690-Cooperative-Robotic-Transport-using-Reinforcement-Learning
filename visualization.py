import matplotlib.pyplot as plt
import numpy as np


def plot_paths(env, paths_dict):
    """
    Plot paths from different algorithms on the maze grid.
    
    Args:
        env: MattressEnv instance
        paths_dict: Dictionary mapping algorithm names to paths
                    e.g., {'VI': vi_path, 'PI': pi_path, 'Q-Learning': q_path}
    """
    # Create figure
    plt.figure(figsize=(12, 12))
    
    # Display the grid as background
    plt.imshow(env.grid, cmap='gray', origin='upper', interpolation='nearest')
    
    # Define colors for different algorithms
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan', 'magenta']
    color_idx = 0
    
    # Plot each path
    for algo_name, path in paths_dict.items():
        if not path:
            continue
        
        # Extract x and y coordinates from path
        x_coords = [state[0] for state in path]
        y_coords = [state[1] for state in path]
        
        # Plot the path as a line
        color = colors[color_idx % len(colors)]
        plt.plot(x_coords, y_coords, color=color, linewidth=2, label=algo_name, alpha=0.7)
        
        # Mark start and end points
        if len(path) > 0:
            plt.plot(x_coords[0], y_coords[0], 'go', markersize=10, label='Start' if color_idx == 0 else '')
            plt.plot(x_coords[-1], y_coords[-1], 'ro', markersize=10, label='Goal' if color_idx == 0 else '')
        
        color_idx += 1
    
    # Add legend, title, and labels
    plt.legend()
    plt.title('Algorithm Path Comparison', fontsize=14, fontweight='bold')
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    
    # Save figure
    plt.savefig('rlc/demo/paths.png', dpi=150, bbox_inches='tight')
    print("Path visualization saved to rlc/demo/paths.png")
    
    plt.close()


def plot_performance(results_dict):
    """
    Plot performance metrics comparing different algorithms.
    
    Args:
        results_dict: Dictionary containing algorithm results
                     e.g., {'value_iteration': {...}, 'policy_iteration': {...}, 'q_learning': {...}}
    """
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Subplot 1: Bar chart comparing time_taken
    algorithms = ['Value Iteration', 'Policy Iteration', 'Q-Learning']
    time_taken = [
        results_dict['value_iteration']['time_taken'],
        results_dict['policy_iteration']['time_taken'],
        results_dict['q_learning']['time_taken']
    ]
    
    bars = ax1.bar(algorithms, time_taken, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ax1.set_ylabel('Time (seconds)', fontsize=12)
    ax1.set_title('Algorithm Execution Time Comparison', fontsize=12, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}s',
                ha='center', va='bottom', fontsize=10)
    
    # Subplot 2: Q-Learning convergence plot
    rewards_per_episode = results_dict['q_learning']['rewards_per_episode']
    episodes = np.arange(1, len(rewards_per_episode) + 1)
    
    # Plot raw rewards
    ax2.plot(episodes, rewards_per_episode, alpha=0.3, color='blue', label='Raw Rewards', linewidth=0.5)
    
    # Calculate and plot 100-episode rolling average
    window_size = 100
    if len(rewards_per_episode) >= window_size:
        rolling_avg = []
        for i in range(len(rewards_per_episode)):
            start_idx = max(0, i - window_size + 1)
            rolling_avg.append(np.mean(rewards_per_episode[start_idx:i+1]))
        ax2.plot(episodes, rolling_avg, color='red', label=f'{window_size}-Episode Rolling Average', linewidth=2)
    
    ax2.set_xlabel('Episode', fontsize=12)
    ax2.set_ylabel('Total Reward', fontsize=12)
    ax2.set_title('Q-Learning Convergence', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    plt.savefig('rlc/demo/performance.png', dpi=150, bbox_inches='tight')
    print("Performance visualization saved to rlc/demo/performance.png")
    
    plt.close()
