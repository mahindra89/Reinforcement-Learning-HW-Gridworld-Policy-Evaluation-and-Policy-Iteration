# Reinforcement Learning Homework 2 - Gridworld Policy Evaluation and Policy Iteration

## Overview
This project implements a **10 x 10 stochastic Gridworld** for a Reinforcement Learning homework assignment. The notebook builds the environment, evaluates policies, improves a local region near the goal, and runs full **Policy Iteration** to compute an optimal policy.

The work is divided into four main parts:

1. **Designing the environment**
   - Create a 10 x 10 maze-like Gridworld
   - Define the start state, goal state, and fence locations
   - Use 4 discrete actions: Up, Down, Left, Right
   - Use stochastic transitions where the intended action happens with probability 0.7

2. **Policy Evaluation**
   - Create a random deterministic policy
   - Evaluate its value function iteratively
   - Plot the value function and convergence behavior

3. **Localized Policy Optimization**
   - Improve actions only within a radius of 2 from the goal
   - Compare the improved policy with the original random policy

4. **Policy Iteration**
   - Run full Policy Iteration until the policy becomes stable
   - Visualize early, middle, and final policy/value stages
   - Compare results for two discount factors: 0.975 and 0.75

---

## Project File
- `RL_HW2 (1).ipynb` - main Jupyter notebook for Homework 2

---

## Objective
The goal of this project is to study how value functions and policies behave in a stochastic Gridworld setting. The notebook shows:

- how to define a Markov Decision Process (MDP)
- how to evaluate a fixed policy
- how local policy improvements affect value propagation
- how Policy Iteration finds an optimal policy
- how the discount factor changes both values and actions

---

## Environment Setup
The Gridworld is defined with the following settings:

- **Grid size:** 10 x 10
- **Start state:** `(9, 0)`
- **Goal state:** `(0, 9)`
- **Fences:** `(3, 3)`, `(4, 3)`, `(6, 7)`
- **Actions:** Up, Down, Left, Right
- **Step penalty:** `-1`
- **Goal reward:** `0`
- **Main discount factor:** `0.975`
- **Alternative discount factor:** `0.75`
- **Random seed:** `41`

### Transition Model
The environment is **stochastic**:

- The intended action is taken with probability **0.7**
- The remaining probability **0.3** is split equally across the other 3 actions
- So each non-intended action gets probability **0.1**

If an action would move the agent out of bounds or into a fence, the transition keeps the agent in a valid state according to the environment rules used in the notebook.

---

## What the Notebook Does

## Task 1 - Designing the Environment
This section creates the Gridworld and visualizes the maze layout.

### Maze Elements
- `S` represents the start state
- `G` represents the goal state
- `X` represents fence cells

### Output from Task 1
- A visualization of the 10 x 10 maze
- The layout clearly shows the start, goal, and fence locations

---

## Task 2 - Policy Evaluation
This section evaluates a **random deterministic policy**.

### Steps performed
1. Create a random deterministic policy
2. Run iterative Policy Evaluation
3. Compute the value function under that policy
4. Track convergence using the Euclidean norm
5. Visualize the value function as a grid
6. Plot the convergence curve

### Stopping Condition
Policy Evaluation stops when:

`||V_(k+1) - V_k||_2 < 1e-6`

This means the value function has effectively converged.

### Output from Task 2
- A value-function visualization for the random policy
- A convergence plot for the Euclidean norm across iterations
- Printed information such as:
  - number of iterations
  - stopping rule
  - value at the start state

### Interpretation
Under the random policy, the value function is negative almost everywhere because:

- the agent gets a reward of `-1` at each step
- the random policy does not consistently move toward the goal

States closer to the goal generally have better values, but the random action choices make the value landscape less efficient and more noisy.

---

## Task 3 - Localized Policy Optimization
This section modifies the random policy only near the goal.

### What is changed
- The random policy is copied
- For all states within a **radius of 2 steps from the goal**, actions are replaced with shortest-path actions toward the goal
- Outside that region, the original random policy is kept

### Why this matters
Even if only a small region is improved, the better values near the goal propagate backward through Bellman updates and improve the values of more distant states.

### Output from Task 3
- A value-function plot for the modified policy
- Printed comparison of:
  - random-policy value at the start state
  - modified-policy value at the start state
  - improvement at the start state

### Interpretation
This section shows that a locally improved policy can increase the value of states far away from the goal because the agent now has a more reliable way to finish once it gets close enough.

---

## Task 4 - Policy Iteration
This section runs full **Policy Iteration** to compute an optimal policy.

### Steps performed
1. Start with an initial policy
2. Evaluate the current policy
3. Improve the policy greedily using the current value function
4. Repeat until the policy becomes stable

### Stopping Condition
Policy Iteration stops when:

- the improved policy is identical to the current policy

This is the standard stability condition for Policy Iteration.

### Output from Task 4
The notebook generates:

- Value/policy visualization for an **early iteration**
- Value/policy visualization for a **middle iteration**
- Value/policy visualization for the **final converged iteration**
- A convergence plot using the norm:
  - `||V^(pi_(i+1)) - V^(pi_i)||_2`
- Printed information including:
  - number of evaluation steps
  - stopping rule
  - optimal value at the start state

### Interpretation
The results show how useful value information spreads outward from the goal:

- In early iterations, good values are concentrated near the goal
- In middle iterations, the information spreads through more of the grid
- In the final iteration, the policy arrows form a cleaner path structure toward the goal

Policy Iteration converges much faster than simple Policy Evaluation because each policy improvement step makes the behavior more goal-directed.

---

## Discount Factor Comparison
The notebook compares optimal policies for two discount factors:

- `gamma = 0.975`
- `gamma = 0.75`

### What is compared
- optimal value at the start state
- number of states with different optimal actions
- list of states whose actions changed

### Interpretation
#### Higher gamma = 0.975
- future rewards matter more
- the policy reflects stronger long-range planning
- values propagate more strongly through the grid

#### Lower gamma = 0.75
- future rewards are discounted more aggressively
- the policy becomes more local and short-sighted
- value magnitudes become less negative

This comparison shows how the discount factor influences both:
- the shape of the value function
- the structure of the optimal policy

---

## Main Functions in the Notebook
The notebook includes helper functions for:

- generating all valid states
- checking boundaries and fences
- defining deterministic movement
- building the stochastic transition model
- creating a random policy
- finding shortest-path actions toward the goal
- plotting the maze, values, and policies
- plotting convergence curves
- evaluating a policy
- applying local goal-region improvements
- improving a policy greedily
- running Policy Iteration
- counting policy differences between two solutions

---

## Libraries Used
The notebook uses the following Python libraries:

- `numpy`
- `matplotlib`
- `collections.deque`

---

## How to Run
You can run the notebook in:

- Jupyter Notebook
- JupyterLab
- Google Colab

If needed, install the required libraries first:

```bash
pip install numpy matplotlib
```

Then open the notebook and run all cells in order.

---

## Expected Outputs
When the notebook runs successfully, it produces:

1. **Initial maze plot**
2. **Random-policy value-function plot**
3. **Policy-evaluation convergence plot**
4. **Modified-policy value-function plot**
5. **Three policy-iteration stage visualizations**
   - early
   - middle
   - final
6. **Policy-iteration convergence plot**
7. **Printed comparison for two discount factors**

---

## Learning Outcome
This project helps understand several important Reinforcement Learning ideas:

- how to model a Gridworld as an MDP
- how stochastic transitions affect planning
- how Policy Evaluation estimates the value of a fixed policy
- how local improvements can influence global values
- how Policy Iteration converges to an optimal policy
- how the discount factor changes long-term planning behavior

---

## Notes
- The notebook is written in a homework-solution style, with explanation cells between code cells
- The start state is mainly used for visualization and value comparison
- The goal is placed in the top-right corner of the grid
- Fence cells act as blocked states in the environment
- The notebook compares both value changes and policy changes when gamma is changed

---

## Course Information
**Course:** CS 4391/5391 - Reinforcement Learning  
**Assignment:** Homework 2

---

## Author
Prepared for coursework submission.
