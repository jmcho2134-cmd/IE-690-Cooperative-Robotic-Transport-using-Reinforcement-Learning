# Cooperative Robotic Transport: A Comparative Planning Analysis

This project investigates the "Piano Movers' Problem" by modeling a cooperative transport task as a Markov Decision Process (MDP). The goal is to navigate a rigid body (a mattress) through a constrained indoor environment using two physically coupled agents. This work systematically compares classical model-based planning with model-free reinforcement learning.

## Authors
* **Aditya Uday Abhang** – Purdue University, Autonomous and Connected Systems (ACS)
* **Jaemin Cho** – Purdue University, Autonomous and Connected Systems (ACS)

## Problem Statement
The objective is to move a rigid mattress (modeled as a line segment of length L=5) through a 2D grid floor plan derived from an indoor map image.

### Key Specifications:
* **State Space (S):** Defined as $s = (x, y, \theta)$, where $(x, y)$ is the center coordinate and $\theta$ represents 8 discrete orientations in 45-degree increments.
* **Collision Logic:** Validity is verified by ensuring the center and both endpoints (front and back) of the mattress remain within traversable free cells.
* **Actions (A):** Translate (North, South, East, West) and Rotate (flip orientation between horizontal and vertical).
* **Reward Structure:** A sparse reward of +100 for reaching the goal region and a step penalty of -1 to minimize total path length.

## Implemented Algorithms
1. **Value Iteration (VI):** A model-based method using the Bellman optimality equation with a discount factor $\gamma=0.95$.
2. **Policy Iteration (PI):** Alternates between policy evaluation and policy improvement until the policy reaches stability.
3. **Q-Learning:** A model-free reinforcement learning approach.
    * **Distance-Based Reward Shaping:** Implemented a shaping term based on the change in Euclidean distance to the goal to address sparse reward challenges.
    * **Improved Terminal Handling:** Bootstrapping is disabled on terminal steps to stabilize Q-values near the goal.
    * **Exploration:** Uses an epsilon-greedy strategy with decaying learning and exploration rates.

## Performance Comparison
All algorithms were tested on a 100x100 grid map. Results show that all three methods successfully converged to the same optimal path length.

| Algorithm | Computation Time (s) | Iterations / Episodes | Total Reward | Steps |
| :--- | :--- | :--- | :--- | :--- |
| Value Iteration | 47.91 | 72 | 19 | 82 |
| Policy Iteration | 202.32 | 67 | 19 | 82 |
| Q-Learning | 53.21 | 25,000 | 19 | 82 |

## Path Visualization
The following figures illustrate the mattress trajectories obtained by each algorithm. The blue and red lines represent the paths of the front and back endpoints, respectively.

### 1. Value Iteration Path
<img width="496" height="514" alt="스크린샷 2025-12-12 160513" src="https://github.com/user-attachments/assets/0d2c9470-0a57-4b4c-abe6-10d5c9e2af5b" />

### 2. Policy Iteration Path
<img width="500" height="518" alt="스크린샷 2025-12-12 142408" src="https://github.com/user-attachments/assets/fd558a56-2855-4d0e-b4ad-7f64c71e6d43" />


### 3. Q-Learning Path
<img width="497" height="517" alt="스크린샷 2025-12-12 142546" src="https://github.com/user-attachments/assets/7d92ca8e-8e58-45a7-afc9-cade995f58be" />

## Project Structure
* `environment.py`: MDP environment definition and rigid body collision detection logic.
* `solvers.py`: Core implementations of VI, PI, and Q-Learning algorithms.
* `main.py`: Main execution script to run solvers and extract comparison metrics.
* `visualization.py`: Tools for plotting trajectories and performance curves.
* `process_map.py`: OpenCV-based script to convert floor plan images into binary grid maps.

## Requirements
Install dependencies using:
```bash
pip install numpy matplotlib opencv-python
