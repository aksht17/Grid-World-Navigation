# EE675 Assignment 1: Predator-Prey Reinforcement Learning

This repository contains Python code for modeling a predator-prey grid world as a Markov Decision Process (MDP). The implementation supports exact dynamic programming solvers, policy evaluation, and empirical kernel estimation using simulation.

## Project Structure

- `question1/`
  - Expected place for Question 1 implementation.
  - Question 1 covers simulator construction, exact kernel generation, reward construction, sample policy definition, induced policy/kernel/reward computation, and policy evaluation.
  - Note: the current workspace listing does not contain Python source files under this folder.

- `question2/`
  - `kernel.py`: constructs the exact state-action transition kernel for the predator-prey MDP.
  - `reward.py`: constructs the reward matrix for each state-action pair.
  - `value_iteration.py`: computes optimal Q-values using value iteration.
  - `policy_iteration.py`: computes optimal Q-values using policy iteration.
  - `q_value_eval.py`, `state_value_eval.py`: policy evaluation helpers used by policy iteration.
  - `induced_kernel.py`, `induced_reward.py`: compute the induced Markov chain and reward under a policy.
  - `induced_policy.py`: extracts a greedy stochastic policy from Q-values.
  - `main_q2.py`: runs exact solvers for multiple grid sizes and compares value and policy iteration.

- `question3/`
  - `kernel.py`: builds the exact transition kernel for the predator-prey MDP.
  - `reward.py`: constructs the reward matrix.
  - `simulator.py`: simulates one predator-prey step and handles prey respawn.
  - `estimate_kernel.py`: estimates transition probabilities from repeated simulator samples.
  - `value_iteration.py`: computes optimal Q-values from a transition kernel.
  - `main_q3.py`: evaluates estimated kernels versus exact kernels for varying sample counts.

- `EE675_Assignment1_Report.tex`: LaTeX report source describing the implementation and experiments.
- `jayk/`: alternative code and helper runner scripts.

## Problem Summary

The predator-prey MDP uses states defined by predator position $(p_x,p_y)$ and prey position $(r_x,r_y)$ on an $N\times N$ grid. Each state-action pair is represented as a row in a sparse transition matrix $P \in \mathbb{R}^{|S|\,|A| \times |S|}$.

Actions are:
- stay,
- move up,
- move down,
- move left,
- move right.

The reward is 1 when the predator catches the prey by moving into the prey position; otherwise it is 0.

## Prerequisites

Install Python 3 and the required libraries:

```bash
pip install numpy scipy matplotlib
```

If you want to compile the LaTeX report, install a TeX distribution such as MiKTeX or TeX Live.

## How to Run

### Question 1
If Question 1 source files are present under `question1/`, the expected run command is:

```bash
python question1/main_q1.py
```

This would typically generate policy evaluation and kernel generation outputs for the sample policy.

### Question 2
Run the comparison between value iteration and policy iteration:

```bash
python question2/main_q2.py
```

Expected output files:
- `Q2_l1_diff_plot.png`
- `Q2_time_comparison_plot.png`

### Question 3
Run the empirical kernel estimation experiments:

```bash
python question3/main_q3.py
```

Expected output files:
- `Q3_mean.png`
- `Q3_std.png`

## Notes

- `question2/main_q2.py` compares exact value iteration and policy iteration for grid sizes `N = [4, 6, 8, 10, 12]`.
- `question3/main_q3.py` estimates transition kernels for `N = 5` with sample sizes `K = [5, 10, 15, 20, 25]` and aggregates results over five random seeds.
- Both exact solvers use discount factor `gamma = 0.99` and convergence tolerance `1e-6`.

## Output Files

The main experiment outputs are generated as PNG files in the repository root or the appropriate question folders. Regenerate them by rerunning the corresponding `main_q2.py` or `main_q3.py` scripts.
