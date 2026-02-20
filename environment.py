import numpy as np
import os

class MattressEnv:
    def __init__(self):
        self.TRAVERSABLE = 0
        self.WALL = 1
        self.START = 2
        self.GOAL = 3
        
        # Mattress dimensions
        self.mattress_length = 7
        self.mattress_width = 3
        
        # Orientation constants
        self.HORIZONTAL = 0
        self.VERTICAL = 1
        
        # Action constants
        self.ACTION_NORTH = 0
        self.ACTION_SOUTH = 1
        self.ACTION_EAST = 2
        self.ACTION_WEST = 3
        self.ACTION_ROTATE = 4
        
        self.action_space = [0, 1, 2, 3, 4]
        
        # Reward constants
        self.GOAL_REWARD = 100
        self.WALL_PENALTY = -100
        self.STEP_PENALTY = -1
        
        self.start_pos = (15, 15)
        self.goal_pos = (85, 85)
        
        # --- MAP LOADING LOGIC START ---
        # Try to load the processed map file (grid_map.npy)
        # If the file exists, use it. Otherwise, fall back to the default hardcoded maze.
        try:
            # Check for the file in the current directory
            if os.path.exists('grid_map.npy'):
                self.grid = np.load('grid_map.npy')
                print("Successfully loaded map from grid_map.npy")
            else:
                raise FileNotFoundError("grid_map.npy not found")
        except Exception as e:
            print(f"Map loading failed ({e}). Using default hardcoded maze.")
            self.grid = np.zeros((100, 100))
            self._create_maze_with_door()
        # --- MAP LOADING LOGIC END ---
        
        # Initialize state: (x, y, orientation) where (x, y) is the center
        self.state = (self.start_pos[0], self.start_pos[1], self.HORIZONTAL)
    
    def _create_maze_with_door(self):
        # Set outer border to WALL
        self.grid[0, :] = self.WALL  # Top border
        self.grid[-1, :] = self.WALL  # Bottom border
        self.grid[:, 0] = self.WALL  # Left border
        self.grid[:, -1] = self.WALL  # Right border
        
        # Create horizontal wall at y=50 with door opening from x=47 to x=53
        self.grid[50, :47] = self.WALL  # Left part of wall
        self.grid[50, 54:] = self.WALL  # Right part of wall
        # Door opening from x=47 to x=53 (inclusive) is left as TRAVERSABLE
        
        # Place START and GOAL on the grid
        self.grid[self.start_pos[1], self.start_pos[0]] = self.START
        self.grid[self.goal_pos[1], self.goal_pos[0]] = self.GOAL
    
    def reset(self):
        """Reset the state to the initial state and return it."""
        self.state = (self.start_pos[0], self.start_pos[1], self.HORIZONTAL)
        return self.state
    
    def step(self, action):
        """
        Execute an action and update the environment state.
        
        Args:
            action: Integer action (0-4) representing movement or rotation
            
        Returns:
            Tuple (state, reward, done) where state is the new state after the action
        """
        current_state = self.state
        x, y, orientation = current_state
        
        # Calculate next_state based on action
        if action == self.ACTION_NORTH:
            next_state = (x, y - 1, orientation)
        elif action == self.ACTION_SOUTH:
            next_state = (x, y + 1, orientation)
        elif action == self.ACTION_EAST:
            next_state = (x + 1, y, orientation)
        elif action == self.ACTION_WEST:
            next_state = (x - 1, y, orientation)
        elif action == self.ACTION_ROTATE:
            # Flip orientation
            new_orientation = self.VERTICAL if orientation == self.HORIZONTAL else self.HORIZONTAL
            next_state = (x, y, new_orientation)
        else:
            # Invalid action, keep current state
            next_state = current_state
        
        # Check for collision
        has_collided = self._check_collision(next_state)
        
        if has_collided:
            reward = self.WALL_PENALTY
            done = False
            # self.state remains current_state (don't update)
        else:
            reward, done = self._get_reward_and_done(next_state)
            self.state = next_state
        
        return (self.state, reward, done)
    
    def _check_collision(self, state):
        """
        Check if the mattress at the given state collides with walls or goes out of bounds.
        
        Args:
            state: Tuple (x, y, orientation) representing the mattress state
            
        Returns:
            True if collision detected, False otherwise
        """
        x, y, orientation = state
        
        # Determine dimensions based on orientation
        if orientation == self.HORIZONTAL:
            x_length = self.mattress_length
            y_length = self.mattress_width
        else:  # VERTICAL
            x_length = self.mattress_width
            y_length = self.mattress_length
        
        # Calculate bounds
        x_min = x - x_length // 2
        x_max = x + x_length // 2
        y_min = y - y_length // 2
        y_max = y + y_length // 2
        
        # Check all occupied cells
        for cell_x in range(x_min, x_max + 1):
            for cell_y in range(y_min, y_max + 1):
                # Check if outside grid bounds
                if cell_x < 0 or cell_x >= 100 or cell_y < 0 or cell_y >= 100:
                    return True  # Collision: out of bounds
                
                # Check if cell is a wall
                if self.grid[cell_y, cell_x] == self.WALL:
                    return True  # Collision: wall
        
        return False  # No collision
    
    def _get_reward_and_done(self, state):
        """
        Calculate reward and done flag for a given state.
        
        Args:
            state: Tuple (x, y, orientation) representing the mattress state
            
        Returns:
            Tuple (reward, done) where done is True if goal is reached
        """
        if (state[0], state[1]) == self.goal_pos:
            return (self.GOAL_REWARD, True)
        else:
            return (self.STEP_PENALTY, False)
