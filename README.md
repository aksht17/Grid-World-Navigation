# Grid-World Navigation: Learning to Catch a Moving Target

This project studies a predator chasing a randomly moving prey on a square grid. The predator earns a reward whenever it catches the prey, which then respawns so the game can continue. The project asks: **how should the predator choose its moves to collect as much future reward as possible?**

The repository contains two EE675 reinforcement learning assignments by **Akshat Singhania (230102)**. Assignment 1 represents the environment with probability tables and solves it using dynamic programming. Assignment 2 represents the predator's decision rule with a neural network and improves it using sampled experience.

This README starts from the basic concepts, explains every code module, maps the implementation to the assignment questions, and provides execution instructions. It also identifies differences between the assignment specifications, reports, resume points, and current code. Those differences matter when interpreting the saved results.

## Contents

1. [The game and the learning problem](#1-the-game-and-the-learning-problem)
2. [Reinforcement learning vocabulary](#2-reinforcement-learning-vocabulary)
3. [What each assignment asks for](#3-what-each-assignment-asks-for)
4. [Mathematical representation](#4-mathematical-representation)
5. [Assignment 1, Question 1: modeling and policy evaluation](#5-assignment-1-question-1-modeling-and-policy-evaluation)
6. [Assignment 1, Question 2: finding an optimal policy](#6-assignment-1-question-2-finding-an-optimal-policy)
7. [Assignment 1, Question 3: learning a transition model](#7-assignment-1-question-3-learning-a-transition-model)
8. [Assignment 2: a neural policy and policy gradients](#8-assignment-2-a-neural-policy-and-policy-gradients)
9. [Saved results and what they establish](#9-saved-results-and-what-they-establish)
10. [File-by-file guide](#10-file-by-file-guide)
11. [Installation and execution](#11-installation-and-execution)
12. [Implementation differences and limitations](#12-implementation-differences-and-limitations)
13. [Verification performed for this README](#13-verification-performed-for-this-readme)
14. [Troubleshooting and suggested next steps](#14-troubleshooting-and-suggested-next-steps)
15. [Explaining the project and resume points](#15-explaining-the-project-and-resume-points)

## 1. The game and the learning problem

An `N x N` board contains a **predator**, whose actions we control, and a **prey**, which moves randomly. Coordinates run from 1 to N. The initial positions are predator `(1, 1)` and prey `(N, N)`.

For example, on a 4 x 4 board, interpreting the first coordinate as the row:

```text
         column
          1  2  3  4
row  1    D  .  .  .     D = predator / decision-making agent
     2    .  .  .  .     P = prey / moving target
     3    .  .  .  .     . = empty cell
     4    .  .  .  P
```

At a time step, the predator can stay still or move one cell horizontally or vertically. There are no diagonal actions, walls, or obstacles beyond the grid boundary. An invalid predator move leaves it in place. The prey also stays or moves locally at random.

A catch gives reward **+1**; other steps give **0**. After a catch, a new prey appears uniformly in one of the other `N^2 - 1` cells. **A catch does not end the game.** This is a continuing task, unlike a maze that terminates when an agent reaches a fixed goal.

The objective values rewards received sooner more highly than rewards received much later. The discount factor is `gamma = 0.99`. For example, a single reward received at step 10 contributes `0.99^10`, approximately `0.904`, to the return measured at step 0.

The assignment describes one game, but the folders do not all implement identical transition rules. In particular, they differ in how boundary prey moves are sampled and when a catch is checked. [Section 12](#12-implementation-differences-and-limitations) explains those differences before you use one folder's results as a baseline for another.

## 2. Reinforcement learning vocabulary

| Term | Beginner-friendly meaning | Here |
| --- | --- | --- |
| Agent | The decision-maker | Predator |
| Environment | The world the agent interacts with | Grid, prey motion, boundaries, and respawning |
| State, `s` | Information needed to describe the current situation | Both positions: `(pred_x, pred_y, prey_x, prey_y)` |
| Action, `a` | A choice the agent can make | Stay or move in one of four directions |
| Reward, `r` | Immediate feedback | 1 for a catch; otherwise 0 |
| Policy, `pi(a|s)` | Rule assigning action probabilities in each state | A table in Assignment 1; neural network in Assignment 2 |
| Stochastic | Involving randomness | Prey movement, respawn, and sampled predator actions |
| Transition kernel, `P(s'|s,a)` | Probability of each next state after an action | A sparse matrix in Assignment 1 |
| Discounted return | Sum of future rewards with later rewards downweighted | `r_0 + gamma*r_1 + gamma^2*r_2 + ...` |
| State value, `V^pi(s)` | Expected return when starting in state s and following policy pi | One number per state |
| Action value, `Q^pi(s,a)` | Expected return after taking action a first, then following pi | One number per state-action pair |
| Optimal policy | A policy maximizing expected discounted return | Approximated by value/policy iteration for the supplied model |
| Bellman equation | Express today's value as immediate reward plus expected future value | Foundation of the tabular solvers |
| Monte Carlo estimation | Estimate expectations/probabilities using random samples | Transition counts and trajectory-based gradients |
| Trajectory | A sequence of states, actions, and rewards | One sampled rollout in neural training |
| Policy gradient | A direction for changing policy parameters to improve expected reward | REINFORCE-style update in Assignment 2 |
| Learning rate | Size of an optimization step | 0.001 for both neural optimizers |
| Seed | Initialization of a random-number generator | Five fixed NumPy seeds in Question 3 |

The **Markov property** means that the current state and chosen action are sufficient to determine the distribution of the next state; the full history is unnecessary. Both positions are therefore included in the state. The prey's randomness is part of the environment, not a second learning agent.

**Model-based planning versus model-free learning:** Questions 1 and 2 use a specified transition model. Question 3 first estimates a transition model and then plans with it, so it is still model-based. Assignment 2 learns a policy directly from simulator trajectories without constructing a transition matrix; this is the model-free part of the project. There is no Q-learning, DQN, actor-critic, or PPO implementation.

## 3. What each assignment asks for

Original specifications: [Assignment 1](EE675_Assignment1.pdf) and [Assignment 2](EE675_Assignment2.pdf).

| Assignment part | Requested work | Current implementation |
| --- | --- | --- |
| A1 Q1(a-c) | Simulator, transition kernel, reward matrix | `question1/simulator.py`, `kernel.py`, `reward.py` |
| A1 Q1(d) | A stationary stochastic chasing policy | `question1/policy.py` and `helper.py` |
| A1 Q1(e-f) | Policy-induced transition and reward | `induced_kernel.py`, `induced_reward.py` |
| A1 Q1(g-h) | Recursive state-value evaluation, then Q-value evaluation | `state_value_eval.py`, `q_eval.py` |
| A1 Q1(i-j) | Explain methods and plot initial-state value/runtime for N = 5, 10, 15, 20, 25 | Report and saved plots exist; current runner uses N = 4, 6, 8, 10, 12, with plotting commented out |
| A1 Q2(a-c) | Value iteration, greedy policy extraction, policy iteration | `question2/value_iteration.py`, `induced_policy.py`, `policy_iteration.py` |
| A1 Q2(d-e) | Compare state-value L1 difference and runtime for N = 5, 10, 15, 20, 25 | `main_q2.py` uses N = 4, 6, 8, 10, 12 |
| A1 Q3(a) | Estimate every state-action transition distribution from K simulator calls | `question3/estimate_kernel.py` |
| A1 Q3(b-c) | For N = 5 and K = 5, 10, 15, 20, 25, compare Q-functions over five seeds; plot mean/std | `main_q3.py` uses those N/K/seeds, but compares `max_a Q`, i.e. state values, and mixes model conventions |
| A2 Q1(a) | Represent a policy with a PyTorch network for N = 4 | `policy_network.py`: 4 -> 64 -> 64 -> 5 |
| A2 Q1(b) | Obtain an unbiased policy-gradient estimate using the simulator; explain score-function differentiation | `gradient_estimate.py` implements a REINFORCE-style surrogate; its horizon/discount combination needs correction before claiming unbiasedness |
| A2 Q1(c-d) | Implement stochastic gradient ascent and compare Adam learning curves | `simple_SGA.py`, `adam_optimizer.py` |
| A2 Q1(e) | Provide instructions, report, and source files | `readme.txt`, report PDF, and five Python modules |

Submitted reports: [Assignment 1 report](ee675_assignment1/ee675_230102_Akshat_Singhania.pdf) and [Assignment 2 report](ee675_assignment2/ee675_assignment2.pdf). The reports explain the intended methods but contain descriptions that differ from the current code; this README calls those out explicitly.

```mermaid
flowchart TD
    Game[Predator-prey grid world] --> Model[Specified transition and reward model]
    Model --> Evaluation[Q1: evaluate a fixed chasing policy]
    Model --> Planning[Q2: value iteration and policy iteration]
    Game --> Samples[Simulator samples]
    Samples --> Estimate[Q3: estimate transition probabilities]
    Estimate --> Replan[Value iteration on estimated model]
    Planning --> Comparison[Compare values and runtime]
    Replan --> Comparison
    Samples --> Trajectory[A2: sample policy trajectories]
    Trajectory --> Returns[Calculate returns and log probabilities]
    Returns --> Update[SGA or Adam parameter update]
    Update --> Network[Neural action distribution]
    Network --> Trajectory
```

## 4. Mathematical representation

### State/action counts and matrix shapes

Each object has `N^2` possible positions. Their joint position gives `S = N^4` state entries, and there are `A = 5` actions. The code includes entries where both positions coincide, even though post-catch simulators immediately respawn the prey.

| Quantity | Shape | Meaning |
| --- | --- | --- |
| `P` | `(S*A, S)` | Row `s*A + a` contains probabilities of next states |
| `R` | `(S, A)` | Expected immediate reward for each state/action |
| `pi` | `(S, A)` | Action probabilities; each row should sum to 1 |
| `P_pi` | `(S, S)` | Transition matrix after averaging over policy actions |
| `r_pi` | `(S, 1)` | Expected reward under the policy |
| `V` | `(S, 1)` or `(S,)` | One expected return per state |
| `Q` | `(S, A)` | Expected return for each possible first action |

For N = 4, `S = 256`, `P.shape = (1280, 256)`, and `Q.shape = (256, 5)`. For N = 12, `S = 20,736`; at N = 25 it becomes 390,625. Increasing grid width therefore creates much more than a linear increase in work.

A dense transition table has `5*N^8` entries. At N = 12, float32 storage alone would require about **8.6 GB**; at N = 25, about **3.05 TB**, before other arrays. SciPy sparse matrices store nonzero transition probabilities and their indices instead. COO/LIL formats help construct matrices; CSR supports efficient multiplication such as `P.dot(V)`. Sparse storage reduces memory, but does not eliminate the cost of enumerating all state-action pairs.

### Encoding coordinates as one integer

Two encodings coexist. Here `d` means predator and `p` means prey:

```text
Encoding A: Question 1 and Question 3's estimated kernel
state_id = ((dx - 1) + (dy - 1)*N)*N^2 + (px - 1) + (py - 1)*N

Encoding B: Question 2 and Question 3's exact kernel/reward
state_id = (dx - 1)*N^3 + (dy - 1)*N^2 + (px - 1)*N + (py - 1)

state_action_row = state_id*5 + action_id
```

Both encodings are valid individually. Arrays using them cannot be compared or combined without reindexing. For N = 5, predator `(1,2)` and prey `(3,4)` map to **142** with A and **38** with B.

### Bellman equations

The return for a continuing task is:

```text
G_t = r_t + gamma*r_(t+1) + gamma^2*r_(t+2) + ...
V^pi(s) = E[G_t | s_t = s, follow pi]
Q^pi(s,a) = R(s,a) + gamma * sum_s' P(s'|s,a) V^pi(s')
```

To evaluate a stochastic policy, average over its actions:

```text
P_pi(s,s') = sum_a pi(a|s) * P(s'|s,a)
r_pi(s)   = sum_a pi(a|s) * R(s,a)
V^pi      = r_pi + gamma * P_pi * V^pi
```

Rather than invert a large matrix, initialize values to zero and repeatedly apply the last equation. Each pass propagates rewards farther into the future. With discount below one, exact-arithmetic Bellman updates are contractions for a valid finite MDP. The implementation stops when successive values change by less than a tolerance; this is approximate numerical convergence, not symbolic exactness.

Because rewards are between 0 and 1, infinite-horizon discounted values cannot exceed `1/(1-0.99) = 100` for a valid model. That bound is a useful sanity check, not the expected score of a typical policy.

## 5. Assignment 1, Question 1: modeling and policy evaluation

### Simulator

`simulator(N, predator_position, prey_position, action)` returns next predator position, next prey position, and a 0/1 reward. Inputs are copied before modification.

Its action order is:

| ID | Displacement | Direction if the first coordinate is a row |
| --- | --- | --- |
| 0 | `(0, 0)` | Stay |
| 1 | `(0, 1)` | Right |
| 2 | `(0, -1)` | Left |
| 3 | `(1, 0)` | Down |
| 4 | `(-1, 0)` | Up |

The prey samples one of all five commands uniformly. An out-of-bounds command leaves it in place. Both objects move, then coincident positions produce reward 1 and a uniform respawn outside the predator's cell. Crossing through each other's former positions does not count as a catch unless the final positions coincide.

### Analytical kernel and expected reward

The Question 1 kernel enumerates all states, actions, and possible next prey positions. Unlike its simulator, it samples the prey **uniformly over valid destinations** including staying. At a corner, this gives stay probability 1/3; the simulator gives 3/5 because stay and two invalid directions all produce no movement.

If a possible next prey location equals the predator's next location, that probability is distributed uniformly over `N^2 - 1` respawn cells. CSR construction merges duplicate destinations. Kernel generation calls the simulator to obtain the predator's next position but discards its sampled prey position and reward; those calls consume randomness without fixing the boundary discrepancy.

`reward.py` matches the analytical kernel's rule. It returns the probability that the prey's valid random move lands on the predator's next cell: either `1 / number_of_valid_prey_moves` or zero. A **sampled reward** is 0 or 1, while an **expected reward matrix entry** can be fractional.

### The fixed chasing policy

Manhattan distance is `abs(dx-px) + abs(dy-py)`: the number of horizontal/vertical moves needed to reach the prey's current cell.

`helper.xJ1()` scans valid actions in the order above and picks the **first** one minimizing this distance. `policy.py` puts probability 0.5 on that action and distributes the other 0.5 uniformly across the remaining valid actions. Invalid actions receive probability zero.

This is a deliberately stochastic heuristic, not an optimized policy. If multiple actions tie for minimum distance, the code selects one for the 0.5 allocation; it does not split that allocation equally across all minimizers as the report suggests.

### Evaluation and outputs

`induced_kernel.py` weights transition rows by policy probabilities and sums action rows. `induced_reward.py` calculates `sum_a pi(s,a)*R(s,a)`. The main evaluator performs the same averaging directly without calling those helpers.

`state_value_eval()` uses `gamma=0.99`, tolerance **1e-5**, and a maximum of **5,000** sweeps. It breaks before assigning the newest iterate on a converged sweep, so it returns the preceding value vector. `q_eval.py` then uses the Bellman equation to compute Q-values.

`main_q1.py` evaluates the initial state for `N = [4,6,8,10,12]`. Its timer includes kernel construction, policy/reward construction, and evaluation. It prints values and runtimes. **The plotting code is currently commented out**, so running it does not regenerate `value_vs_N.png` or `time_vs_N.png`. Existing images are saved artifacts. To regenerate them, uncomment the two plotting/save blocks, then run from the Question 1 directory.

Question 1 requires N >= 2 for meaningful respawning and the stated policy probabilities. N = 1 is not supported as a complete game configuration.

## 6. Assignment 1, Question 2: finding an optimal policy

Question 1 asks, "How good is this fixed policy?" Question 2 asks, "Which policy gives the highest expected return under this model?"

### The model supplied to the solvers

Question 2 uses Encoding B and changes action IDs 3 and 4: **3 is `(-1,0)` and 4 is `(1,0)`**. Its reward is 1 when the predator's new position equals the prey's **old** position. In that case, the prey immediately respawns. Otherwise, the prey chooses a valid destination uniformly; if it then moves onto the predator, no catch/respawn is handled on that branch during this step.

The kernel and reward are internally paired for that rule, but this is a different timing convention from the Question 1 simulator. Solvers can agree with each other while solving a different model from another folder's simulator.

### Value iteration

Initialize `V=0`, then repeat:

```text
Q(s,a) = R(s,a) + gamma * sum_s' P(s'|s,a) V(s')
V_new(s) = max_a Q(s,a)
```

Stop when `max_s abs(V_new(s)-V(s)) < 1e-6`, then calculate the returned Q-table from the final V. The implementation uses float32 arrays, `gamma=0.99`, and no iteration cap.

The maximum chooses the best first action; the recursive update assumes future choices are also improved. This is dynamic programming using a known model, not learning from an online reward stream.

### Policy iteration

Start with a uniform policy over all five actions, including boundary commands that leave the predator still. Then:

1. Evaluate the current policy using Bellman expectation updates.
2. Calculate its Q-values.
3. Replace it with a greedy policy selecting the highest-Q actions.
4. Repeat until policy stability or the 5,000-iteration outer cap.

`induced_policy()` shares probability uniformly among actions within **1e-5** of the maximum Q-value. Stability uses `np.allclose(..., atol=1e-6)` with NumPy's default relative tolerance. Policy evaluation has tolerance **1e-6** and no inner iteration cap. A final evaluation supplies the returned Q-table.

Value iteration makes comparatively cheap improvement sweeps. Policy iteration can need fewer outer improvements but repeatedly evaluates a policy, so fewer outer iterations do not necessarily mean lower runtime.

### What the comparison measures

`main_q2.py` uses N = 4, 6, 8, 10, 12 and calculates:

```text
V_VI(s) = max_a Q_VI(s,a)
V_PI(s) = max_a Q_PI(s,a)
L1_difference = sum_s abs(V_VI(s) - V_PI(s))
```

This is an unnormalized sum over **state values**, not a difference over all Q entries. More states can increase this sum even when individual discrepancies remain small. Close values indicate agreement between solvers for the supplied model; they do not validate the simulator or prove all Q entries are identical.

The script separately times VI and PI **after** kernel/reward construction. That timing scope differs from Question 1's full computation timer. It saves `Q2_l1_diff_plot.png` and `Q2_time_comparison_plot.png` in the current working directory. `test_q2.py` is a small N=4 calculation script, not an assertion-based test suite, and prints no summary.

## 7. Assignment 1, Question 3: learning a transition model

Suppose the transition probabilities are unknown but a simulator is available. For every state-action pair, `estimate_kernel(N,K)` independently samples the next state K times and records frequencies:

```text
P_hat(s'|s,a) = number of samples landing in s' / K
total simulator calls = S*A*K = 5*N^4*K
```

Each sample contributes `1/K` to a sparse matrix entry; duplicate row/column entries are summed during CSR construction. This is access to arbitrary simulator states, not one continuous exploration trajectory. It estimates transitions only; the exact reward matrix is reused.

For N = 5, S = 625 and there are 3,125 state-action pairs:

| K | Simulator calls for one estimated kernel |
| --- | --- |
| 5 | 15,625 |
| 10 | 31,250 |
| 15 | 46,875 |
| 20 | 62,500 |
| 25 | 78,125 |

Across all five K values and five seeds, the configured experiment uses **1,171,875 simulator calls**, plus value-iteration computation. Larger K improves sampling coverage in a consistent model, but does not guarantee monotonic improvement in every finite experiment.

`main_q3.py` computes an exact reference, then loops over seeds `[1,2,3,4,5]` and K values `[5,10,15,20,25]`. It sets NumPy's seed once per seed loop, rather than resetting it separately for every K. It calculates state-value L1 differences, their mean, and population standard deviation (`np.std`, default `ddof=0`). It saves `Q3_mean.png` and `Q3_std.png`.

The local `value_iteration()` returns `(Q, failure_flag)`. It catches exceptions and returns the reward matrix as Q with the flag set; the main script ignores the flag. It also breaks before copying the final converged value update.

**Current comparison limitation:** estimated transitions use Encoding A and the simulator's action order; exact transitions and rewards use Encoding B and the opposite order for actions 3/4. The simulator checks catches after prey motion, while the exact model checks against the old prey position. Consequently, the estimated matrix is combined with a reward table for differently indexed states/actions and different dynamics. Increasing K cannot correct these structural differences. The current curves should not be presented as a clean demonstration of convergence to the exact model.

## 8. Assignment 2: a neural policy and policy gradients

Assignment 2 uses a 4 x 4 grid. Instead of storing five probabilities for every possible state, a neural network maps the four coordinates to an action distribution. Its parameters are shared across states.

### State encoding and network

`encode_state()` transforms each coordinate using `(coordinate-1)/(N-1)`. Values therefore lie in **[0,1]**, not [-1,1] as stated in the report. For the initial state on a 4 x 4 board, the input is `[0,0,1,1]`.

```text
4 normalized coordinates
        |
        v
Linear(4,64) -> ReLU
        |
        v
Linear(64,64) -> ReLU
        |
        v
Linear(64,5) -> five logits
        |
        v
Categorical(logits=logits) -> sample one action and compute its log probability
```

There are three trainable linear layers, two hidden ReLU layers, and **4,805 trainable parameters** including biases: `(4*64+64) + (64*64+64) + (64*5+5)`.

A **logit** is an unrestricted score. `Categorical(logits=...)` converts logits into normalized action probabilities, equivalent to a softmax distribution:

```text
pi(a|s) = exp(logit_a) / sum_b exp(logit_b)
```

`forward()` returns logits, not already-normalized probabilities. `select_action()` samples an action and returns its integer ID plus differentiable `log_prob`. Sampling keeps behavior stochastic; there is no epsilon-greedy rule or invalid-action mask. Boundary commands may be selected and result in staying still.

### Simulator and sampled trajectories

The action order matches Question 1's simulator: stay, `(0,1)`, `(0,-1)`, `(1,0)`, `(-1,0)`. Both objects move, then a catch is checked and the prey respawns. The prey chooses from all five commands uniformly; invalid commands become stay. The report's claim of uniform sampling over valid moves is therefore inaccurate at boundaries.

Every policy update starts at predator `(1,1)`, prey `(4,4)`. The rollout length is:

```text
L = min(Geometric(1-gamma), 300)
gamma = 0.99
```

The code draws `T = geometric(0.01)-1`, caps T at 299, then executes `T+1` steps. Thus L is at least 1 and at most 300. Before capping, the expected length is 100; after capping it is approximately `sum(t=0..299) 0.99^t = 95.1`. This is a sampling cutoff, not a terminal state in the grid game. Catching prey does not end the rollout.

### Return-to-go and the score function

After sampling actions, the code records each action's log probability and reward. It computes a discounted return-to-go backward through the trajectory:

```text
G = 0
for reward in reversed(rewards):
    G = reward + gamma*G
    store G for that time step
```

For rewards `[0,1,0,1]`, these returns are approximately `[1.9603,1.9801,0.99,1]` at gamma 0.99. Each action is associated with later rewards it could have helped cause, rather than receiving only its immediate reward.

The true learning goal is expected reward. The differentiable expression used to obtain an update is a **surrogate**, not the reward itself:

```text
surrogate = sum_t log pi_theta(a_t|s_t) * G_t
gradient estimate = sum_t grad_theta log pi_theta(a_t|s_t) * G_t
logged return = sum_t gamma^t * r_t
```

`Categorical.log_prob()` computes log probabilities; `.backward()` uses PyTorch automatic differentiation to obtain the **score function** `grad_theta log pi_theta(a_t|s_t)` through the network. It does not differentiate through NumPy prey motion, reward generation, or the sampled action itself. Sampled returns are treated as numerical weights.

`gradient_estimate()` returns the differentiable surrogate tensor and a Python numeric return for plotting. It does not return an already-computed gradient vector; the caller invokes `.backward()`.

There is no learned value baseline, return normalization, entropy bonus, gradient clipping, or multi-trajectory batch. In particular, the original `readme.txt` claimed normalization, but the source does not perform it.

### Simple stochastic gradient ascent (SGA)

`simple_SGA.py` creates a new network and repeats 1,000 updates:

1. Clear existing gradients with `policy_net.zero_grad()`.
2. Sample one trajectory and calculate the surrogate.
3. Call `objective.backward()`.
4. Under `torch.no_grad()`, update each parameter with `parameter += 0.001 * parameter.grad`.
5. Print and store that trajectory's discounted reward.

The positive sign performs **ascent**: increase the surrogate. The learning rate is fixed. `no_grad()` prevents the parameter update itself from becoming part of the next differentiation graph.

### Adam

`adam_optimizer.py` also initializes a new network, samples one trajectory per update, and runs 1,000 updates at learning rate 0.001. It uses `torch.optim.Adam`, which maintains running estimates of gradient magnitude/direction to adapt parameter updates.

PyTorch optimizers ordinarily minimize a loss, so the script sets `loss = -objective`, backpropagates, then calls `optimizer.step()`. Minimizing the negative surrogate corresponds to maximizing it. SGA and Adam optimize the same implemented surrogate, but they do not share initial weights or random trajectories by default.

### Logging and smoothing

Both runners save raw sampled returns and a **20-update moving average** to a PNG. The moving average is a visualization only; it does not change training. A rollout may end quickly or collect several catches, making single-trajectory returns noisy even if the policy is improving.

Each function returns `(policy_net, reward_log)` to its caller. The command-line runners do not save a model checkpoint, numeric training log, evaluation policy, or replay animation. Running them again initializes and trains a new network.

### Important estimator caveat

The assignment requests an unbiased gradient estimate for the discounted objective. Random geometric stopping can implement discounting, but this code combines that stopping rule with explicit discounted returns and a hard cap. Its comment claiming unbiasedness is not sufficient justification.

For t below the cap, survival probability is `P(L>t)=gamma^t`. The logged reward additionally multiplies `r_t` by `gamma^t`, so its expectation weights the underlying continuing process by **gamma^(2t)** rather than gamma^t, up to the cap. It is not directly comparable to the tabular infinite-horizon value at gamma 0.99.

The gradient surrogate has a related issue. Reward at step k contributes to the score term at t <= k with explicit factor `gamma^(k-t)` and requires survival through k, whose probability is `gamma^k`. The expected coefficient is therefore `gamma^(2k-t)`, whereas the gradient of the intended start-state discounted objective uses `gamma^k` for that reward's contribution to every earlier score term. Capping at 300 adds truncation.

The source is consequently best described as a **REINFORCE-style sampled policy update**, not a verified unbiased estimator for the original infinite-horizon objective. A consistent horizon/discount design should be established before treating neural returns as directly comparable to exact planning values.

## 9. Saved results and what they establish

These images are existing repository artifacts. Values mentioned below are approximate readings of the plots, not recovered raw experiment logs. Runtime depends on hardware, dependencies, and timing scope.

### Question 1: fixed-policy value and computation time

| Initial-state value | Full computation time |
| --- | --- |
| ![Saved Q1 state value across grid sizes](ee675_assignment1/question1/value_vs_N.png) | ![Saved Q1 runtime across grid sizes](ee675_assignment1/question1/time_vs_N.png) |

The saved value declines from roughly 9 at N=4 to 1.7 at N=12, while runtime increases. A larger board generally delays encounters and expands the state space. This experiment evaluates a fixed heuristic under Question 1's analytical model; it does not show the optimal value or validate the simulator's boundary distribution.

### Question 2: VI versus PI

| State-value L1 difference | Solver time comparison |
| --- | --- |
| ![Saved Q2 state-value differences](ee675_assignment1/question2/Q2_l1_diff_plot.png) | ![Saved Q2 solver runtimes](ee675_assignment1/question2/Q2_time_comparison_plot.png) |

The value functions are close, but the plotted L1 sum is not exactly zero: it reaches approximately 0.069 at N=12. VI is faster than PI in these saved runs. Neither plot proves identical Q-functions, and the runtime chart excludes model construction.

### Question 3: estimated-model comparison

| Mean error across seeds | Standard deviation across seeds |
| --- | --- |
| ![Saved Q3 mean state-value error](ee675_assignment1/question3/Q3_mean.png) | ![Saved Q3 standard deviation](ee675_assignment1/question3/Q3_std.png) |

The mean falls from about 12,000 at K=5 to about 9,050 at K=20, then rises slightly at K=25. Standard deviation also changes non-monotonically. These are state-value error sums despite the assignment's Q-function request. The indexing, action, and dynamics mismatches mean the curves cannot isolate sampling error or establish convergence to the correct exact solution.

### Assignment 2: learning curves

| Simple SGA | Adam |
| --- | --- |
| ![Saved SGA learning curve](ee675_assignment2/sga_learning_curve.png) | ![Saved Adam learning curve](ee675_assignment2/adam_learning_curve.png) |

Both saved runs fluctuate substantially. Adam's moving average is generally higher during much of the latter part of its plotted run. This supports a qualitative observation about those runs, not a general proof that Adam converges faster or always learns a better policy. There are no repeated seeded optimizer comparisons, confidence intervals, independent evaluation trajectories, or saved trained models. The random-horizon return caveat also applies.

## 10. File-by-file guide

The folders intentionally contain similarly named modules. Run each experiment in its own folder or a separate Python process so `kernel`, `reward`, and `simulator` imports resolve to the matching implementation.

### Assignment 1, Question 1

Paths below are under [`ee675_assignment1/question1/`](ee675_assignment1/question1/).

| File | Function or role |
| --- | --- |
| `helper.py` | `xJ1`: first distance-minimizing action; `p0p`: Encoding A; `q09`: valid predator actions |
| `simulator.py` | `s1m`, exported as `simulator`: sample both moves, reward, and respawn |
| `kernel.py` | `u8u8`, exported as `kernel`: analytical sparse transition table |
| `reward.py` | `r22`, exported as `reward`: expected capture probability table |
| `policy.py` | `a2f`, exported as `policy`: 0.5 chasing action plus random other valid actions |
| `induced_kernel.py` | `iK`, exported as `induced_kernel`: policy-weighted transitions |
| `induced_reward.py` | `iR`, exported as `induced_reward`: policy-weighted expected rewards |
| `state_value_eval.py` | `sVV`, exported as `state_value_eval`: iterative policy evaluation |
| `q_eval.py` | `qv9`, exported as `q_value_eval`: evaluate every possible first action |
| `main_q1.py` | `z9z9(n)` computes initial-state value; top-level loop prints the grid sweep; plot code is commented out |
| `value_vs_N.png`, `time_vs_N.png` | Saved Q1 plots |

The unusual short function names are present in the source; the aliases are the readable names imported elsewhere. `q_eval.py` exports `q_value_eval`, but the filename is not `q_value_eval.py` in this folder.

### Assignment 1, Question 2

Paths below are under [`ee675_assignment1/question2/`](ee675_assignment1/question2/).

| File | Role |
| --- | --- |
| `kernel.py` | `state_to_idx` uses Encoding B; `kernel` assembles COO then converts to CSR |
| `reward.py` | `reward_function`: binary reward against the prey's old position |
| `induced_kernel.py` | Sparse policy-selection matrix multiplied by the full kernel |
| `induced_reward.py` | Expected immediate reward under a policy |
| `state_value_eval.py` | Evaluate a fixed policy to tolerance 1e-6 |
| `q_value_eval.py` | Convert evaluated V into Q |
| `induced_policy.py` | Extract a greedy stochastic policy, sharing probability across near-ties |
| `value_iteration.py` | Bellman optimality iteration and final Q-table |
| `policy_iteration.py` | Repeated policy evaluation and greedy improvement |
| `main_q2.py` | Grid-size sweep, state-value error, separate solver timing, two plots |
| `test_q2.py` | N=4 solver calculation with no assertions or printed results |
| `Q2_l1_diff_plot.png`, `Q2_time_comparison_plot.png` | Saved Q2 plots |

### Assignment 1, Question 3

Paths below are under [`ee675_assignment1/question3/`](ee675_assignment1/question3/).

| File | Role |
| --- | --- |
| `simulator.py` | Both objects move; prey samples valid destinations uniformly; capture after both moves |
| `estimate_kernel.py` | Encoding A, K independent samples per state/action, sparse empirical distribution |
| `kernel.py` | Encoding B, exact-model baseline with old-prey-position capture; LIL construction converted to CSR |
| `reward.py` | Binary expected-reward table matching the exact model's indexing/actions |
| `value_iteration.py` | Returns `(Q, failure_flag)`; exception fallback returns R |
| `main_q3.py` | N=5, five K values and seeds, state-value differences, mean/std plots |
| `Q3_mean.png`, `Q3_std.png` | Saved Q3 plots |

### Assignment 2 and supporting files

| Path | Role |
| --- | --- |
| [`ee675_assignment2/policy_network.py`](ee675_assignment2/policy_network.py) | `PolicyNet`, coordinate normalization, action map, categorical sampling |
| [`ee675_assignment2/simulator.py`](ee675_assignment2/simulator.py) | Random five-command prey motion, boundaries, capture, respawn |
| [`ee675_assignment2/gradient_estimate.py`](ee675_assignment2/gradient_estimate.py) | Random-horizon trajectory, returns, differentiable surrogate, logged reward |
| [`ee675_assignment2/simple_SGA.py`](ee675_assignment2/simple_SGA.py) | Manual ascent training and smoothed reward plot |
| [`ee675_assignment2/adam_optimizer.py`](ee675_assignment2/adam_optimizer.py) | Adam training on negative surrogate and smoothed reward plot |
| `ee675_assignment2/*_learning_curve.png` | Saved neural training curves |
| [`ee675_assignment1/README.md`](ee675_assignment1/README.md), [`ee675_assignment2/readme.txt`](ee675_assignment2/readme.txt) | Short local execution guides pointing to this explanation |
| `EE675_Assignment1.pdf`, `EE675_Assignment2.pdf` | Original assignment questions |
| `ee675_assignment1/ee675_230102_Akshat_Singhania.pdf` | Assignment 1 report |
| `ee675_assignment2/ee675_assignment2.pdf` | Assignment 2 report |
| [Project resume points](<grid world navigation resume.png>) | Image containing the project's resume claims |
| `__pycache__/` | Generated Python bytecode; not source code or experimental results |

There is no requirements/lock file, notebook, command-line argument parser, GUI, saved policy checkpoint, raw results CSV, or LaTeX report source in this directory. Earlier documentation referenced `jayk/`, a `solution/` folder, and `.tex` files that are not present in this checkout.

## 11. Installation and execution

### Dependencies

Use Python 3 with NumPy, SciPy, and Matplotlib for Assignment 1. Assignment 2 additionally needs PyTorch. The project has no pinned dependency versions. Python 3.11.9, NumPy 2.4.6, SciPy 1.17.1, and Matplotlib 3.11.2 were available for the small Assignment 1 checks described below; PyTorch was unavailable for this documentation review.

From the project root in PowerShell:

```powershell
Set-Location 'C:\Users\aksha\Desktop\Placement\Projects\Grid World Navigation- RL'
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy scipy matplotlib
# Needed only for Assignment 2:
.\.venv\Scripts\python.exe -m pip install torch
```

Installation requires access to a package source. No API keys, external dataset, or GPU are required by these scripts. The code uses CPU tensors by default. Using the virtual environment's Python directly avoids needing to change PowerShell activation policy.

### Run Assignment 1

The following commands start at the project root and use `Push-Location`/`Pop-Location` to put generated plots beside the corresponding source:

```powershell
# Q1: prints fixed-policy values and end-to-end computation times
Push-Location .\ee675_assignment1\question1
..\..\.venv\Scripts\python.exe main_q1.py
Pop-Location

# Q2: computes VI/PI comparisons and saves two PNGs
Push-Location .\ee675_assignment1\question2
..\..\.venv\Scripts\python.exe main_q2.py
Pop-Location

# Q3: runs all five seeds and all five sample counts; saves two PNGs
Push-Location .\ee675_assignment1\question3
..\..\.venv\Scripts\python.exe main_q3.py
Pop-Location
```

Q1 prints progress and a final table. Q2 may run silently until plots are written. Q3 prints exact-model computation, seed progress, and a completion message. The full Q3 experiment makes over a million simulator calls, so it can take substantially longer than a small check.

**Q1 plot generation requires uncommenting its existing plot/save blocks.** All `savefig()` paths are relative to the current working directory. Running a script by its full path from elsewhere writes images elsewhere. Re-running plotting/training scripts overwrites same-named PNGs in that directory; copy saved artifacts first if you want to preserve them.

### Run Assignment 2

```powershell
Push-Location .\ee675_assignment2
..\.venv\Scripts\python.exe simple_SGA.py
..\.venv\Scripts\python.exe adam_optimizer.py
Pop-Location
```

Each script initializes a separate network, prints one discounted return per update for 1,000 updates, and saves its own learning-curve PNG. Neither opens an interactive game nor saves trained weights. The console's "iteration" means one policy update using one sampled trajectory, not one environment step.

### Small checks before full sweeps

Within the activated environment, or using its Python executable as above, this N=4 Question 2 calculation verifies the probability rows and reports both value and Q differences without creating plot files:

```powershell
Push-Location .\ee675_assignment1\question2
@'
import numpy as np
from kernel import kernel
from reward import reward_function
from value_iteration import value_iteration
from policy_iteration import policy_iteration

P = kernel(4)
R = reward_function(4)
assert np.allclose(np.asarray(P.sum(axis=1)).ravel(), 1)
Q_vi = value_iteration(P, R)
Q_pi = policy_iteration(P, R)
print("V L1:", np.abs(Q_vi.max(axis=1) - Q_pi.max(axis=1)).sum())
print("Q L1:", np.abs(Q_vi - Q_pi).sum())
'@ | ..\..\.venv\Scripts\python.exe -B -
Pop-Location
```

For a short neural smoke run after installing PyTorch, execute from `ee675_assignment2` in a fresh process:

```python
import numpy as np
import torch
import simple_SGA as experiment

np.random.seed(42)
torch.manual_seed(42)
experiment.num_iterations = 10
network, rewards = experiment.simple_SGA()
```

This still writes `sga_learning_curve.png`; use a separate working output directory if preserving the existing curve. Ten updates only check execution, not learning quality. Change the imported module to `adam_optimizer` and call `run_adam()` for the corresponding Adam check. A 20-point moving average is only drawn when at least 20 rewards exist.

### Experiment configuration and reproducibility

| Setting | Where to change it | Current value |
| --- | --- | --- |
| Q1 grid sweep | `question1/main_q1.py`: `N` | `[4,6,8,10,12]` |
| Q2 grid sweep | `question2/main_q2.py`: `N_list` | `[4,6,8,10,12]` |
| Q3 grid, samples, seeds | `question3/main_q3.py` | N=5; K=5/10/15/20/25; seeds=1/2/3/4/5 |
| Tabular discount/tolerances | Individual evaluation/iteration files | gamma=0.99; Q1 tolerance 1e-5, Q2/Q3 1e-6 |
| Neural rollout grid/discount | `gradient_estimate.py` | N=4, gamma=0.99 |
| Rollout cap | `gradient_estimate(..., max_steps=300)` | 300 |
| Training updates and learning rate | Each optimizer script | 1,000 and 0.001 |
| Plot smoothing | Each optimizer script | 20 rewards |

There are no CLI flags for these settings. For example, passing `--iterations 10` to a script does not change its hardcoded loop. Use a deliberate source edit or import the module and set its exposed global before calling the runner.

For repeatable neural experiments, seed **both** NumPy and PyTorch before network construction and sampling. The existing runners do not set seeds. A fair optimizer comparison additionally needs matched initial parameters, multiple seeds, a fixed evaluation protocol, and saved numeric results; using the same learning rate alone does not supply those controls.

## 12. Implementation differences and limitations

### Environment conventions are not shared

| Component | State encoding | Actions 3 / 4 | Prey at boundaries | Capture timing |
| --- | --- | --- | --- | --- |
| Q1 simulator | Coordinate inputs | `(1,0)` / `(-1,0)` | Sample all five commands; invalid means stay | After both move |
| Q1 kernel/reward | A | `(1,0)` / `(-1,0)` | Uniform over valid destinations | After both move |
| Q2 kernel/reward | B | `(-1,0)` / `(1,0)` | Uniform over valid destinations on non-capture branch | Predator new position versus prey old position |
| Q3 exact kernel/reward | B | `(-1,0)` / `(1,0)` | Uniform over valid destinations on non-capture branch | Predator new position versus prey old position |
| Q3 simulator/estimated kernel | A for matrix | `(1,0)` / `(-1,0)` | Uniform over valid destinations | After both move |
| Assignment 2 simulator | Four normalized coordinates used by policy | `(1,0)` / `(-1,0)` | Sample all five commands; invalid means stay | After both move |

A simple example illustrates why timing matters: predator `(1,1)`, prey `(1,2)`, action `(0,1)`. Q2 gives an immediate reward of 1 because the predator reaches the prey's old cell. In an after-both-move simulator, the prey can leave that cell, so the catch is not certain.

Similarly, row sums of one prove that a matrix is a probability kernel, but do not prove that it describes the same process as the simulator.

### Claims that need qualification

| Statement in specifications, reports, or resume notes | What the current code/evidence supports |
| --- | --- |
| Experiments use N=5,10,15,20,25 | Required by A1 Q1/Q2; current runners and saved plots use 4,6,8,10,12 |
| Exact Bellman solution | Analytical transition model with numerical iterative solution and stopping tolerances |
| Identical VI/PI Q-functions, L1 -> 0 | Main Q2 plot compares V, not Q; saved differences are small but nonzero |
| Monte Carlo model-free dynamics estimation | Q3 explicitly estimates P and then plans, so it is model-based |
| Q-value convergence with increasing K | Main Q3 measures V differences and mixes incompatible models/indices |
| Uniform valid prey moves throughout | Q1 and A2 simulators instead sample all commands, changing boundary stay probability |
| Sample policy splits 0.5 across all closest actions | Q1 chooses the first closest action for the 0.5 allocation |
| Neural inputs normalized to [-1,1] | Source uses [0,1] |
| Network directly returns softmax probabilities | Source returns logits; `Categorical` constructs the probability distribution |
| Returns are normalized | No normalization exists in `gradient_estimate.py` |
| Unbiased discounted policy gradient | Geometric stopping, explicit discounting, and truncation require correction/justification |
| Adam definitively converges faster | Saved single-run curves suggest better later returns; no controlled repeated evaluation establishes convergence speed |
| All convergence tolerances are 1e-6 | Q1 evaluation uses 1e-5 |
| Q1 plots regenerate with the runner | Plotting blocks are commented out |

Other practical limits: Q2/Q3 value iteration and Q2's inner policy evaluation have no iteration cap; convergence can be sensitive to float32 precision. Q3's failure flag is ignored by its runner. Numerical outputs are not saved separately from plots. No code verifies agreement between the exact kernel and a simulator, and `test_q2.py` contains no assertions. The project provides experiments rather than a packaged navigation application.

## 13. Verification performed for this README

The documentation review on **13 November 2026** covered both assignment specifications, both submitted reports, all **32 Python files**, the project-points image, both existing local guides, and all eight saved result plots.

All 32 source files passed Python AST syntax parsing. The following small computations were executed in separate Python processes without overwriting result plots:

| Check | Observed result |
| --- | --- |
| Q1, N=4 kernel | Shape `(1280,256)`, 8,600 stored nonzeros; maximum row-sum error about `1.19e-7` |
| Q1 policy rows | Maximum sum-to-one error about `1.11e-16` |
| Q1 initial-state value | Approximately **8.987928** |
| Q1 Bellman residual | Approximately **9.99e-6**, consistent with its 1e-5 stopping scale |
| Q1 simulator corner check | 10,000 samples gave stay frequency **0.6007** versus analytical-kernel probability **1/3** |
| Q2, N=4 kernel | Shape `(1280,256)`, 6,000 stored nonzeros; row sums equal 1 in the check |
| Q2 VI/PI agreement | V L1 approximately **0.000541687**; Q L1 approximately **0.00284195** |
| Q2 VI initial-state value | Approximately **35.707577** under the Q2 model |
| Q3 small execution | N=2, K=5: 400 simulator calls; normalized empirical rows; both solver failure flags false |
| Q3 indexing diagnostic | Same physical N=5 state maps to exact index **38** and estimated index **142** |

The Q1 and Q2 initial-state values should not be treated as a controlled heuristic-versus-optimal comparison: their transition/reward conventions differ. Likewise, a successful Q3 run verifies execution, not the validity of its comparison.

Full grid-size sweeps and neural training were not rerun during this update. PyTorch is not installed in the review environment, so neural behavior was inspected from source, reports, and saved curves rather than newly executed. The saved plots remain unchanged.

## 14. Troubleshooting and suggested next steps

| Symptom | Explanation or action |
| --- | --- |
| `ModuleNotFoundError: numpy/scipy/matplotlib/torch` | Install the needed package into the same Python environment used to launch the script |
| Wrong `kernel`, `reward`, or `simulator` imported | Run each question in its own directory/process; imported module names can remain cached in notebooks |
| No new Q1 images | Its plotting blocks are commented out |
| PNG appears in an unexpected folder | `savefig` uses the current working directory |
| No live window or animation | Scripts save static plots; they do not implement a visual grid game |
| Q2 appears silent | The full runner does not print per-grid progress |
| Large N is slow or memory-heavy | Joint state count is N^4; use a small grid before expanding toward the assignment's requested sizes |
| Q3 error remains large as K grows | Resolve encoding/action/reward/dynamics mismatches before attributing error to sampling |
| Training has many zero or highly variable returns | One stochastic trajectory per update, variable length, random actions, and prey motion create substantial variance |
| No moving-average curve in a short run | Fewer than 20 logged rewards |
| Training results change on rerun | Neural scripts do not set random seeds or reuse initial weights |
| No model file after training | Scripts return the network in memory but do not call `torch.save` |
| Passing command-line options has no effect | Experiment parameters are hardcoded globals, not parsed arguments |

The most useful improvement sequence is:

1. Define one environment specification: action order, coordinate encoding, boundary behavior, and capture timing.
2. Share that specification across simulators, exact kernels, estimated kernels, and reward construction.
3. Check analytical probabilities against empirical simulator frequencies for interior, edge, corner, and capture cases.
4. Compute the assignment's requested Q-function errors after applying consistent indexing; retain V errors as a separately labeled metric.
5. Make the neural horizon and discount treatment consistent with the target objective, then compare against a matching exact baseline.
6. Add iteration caps/failure reporting, controlled seeds, raw result logs, and saved models before making stronger convergence claims.

These are proposed improvements. This documentation update does not change the algorithms or repair those inconsistencies.

## 15. Explaining the project and resume points

### A beginner-friendly explanation

> I built a simulated chase game to study reinforcement learning. The state contains the positions of a predator and a randomly moving prey. Catching the prey earns a reward, and the prey respawns so the game continues. First, I represented movement probabilities with sparse matrices and evaluated a fixed chasing strategy. Then I implemented value iteration and policy iteration to optimize decisions under an analytical model. I also estimated transition probabilities from simulator samples. Finally, I used a small PyTorch network to choose actions and trained it with sampled policy-gradient updates using both manual gradient ascent and Adam.

### Mapping the project points to code

| Project point | Supporting implementation | Qualification |
| --- | --- | --- |
| Formulated predator-prey navigation as a discounted MDP | State/action definitions, sparse kernels, rewards, gamma=0.99 | Environment conventions currently differ across folders |
| Implemented value and policy iteration | Q2 solvers and comparison plots | Approximate numerical solutions; plotted agreement is over V |
| Created analytical Bellman baselines | Kernel/reward construction and recursive evaluation | Baseline is only valid for the model actually encoded |
| Used Monte Carlo samples to estimate dynamics | Q3 empirical counts and repeated-seed experiment | Model-based estimation; current comparisons require consistency fixes |
| Built a three-linear-layer MLP policy | `PolicyNet`: 4 -> 64 -> 64 -> 5 | Two hidden ReLU layers; categorical distribution from logits |
| Compared SGA and Adam | Two training scripts and saved learning curves | Qualitative single-run evidence, not a statistically controlled speed/convergence result |

### Questions you should be able to answer

| Question | Short answer |
| --- | --- |
| Why include both positions? | The best move depends on where the predator and prey are now |
| Why are there N^4 states? | Each object can occupy N^2 cells, giving N^2 times N^2 joint positions |
| Why discount future rewards? | It gives more weight to earlier catches and makes the continuing return finite |
| How do V and Q differ? | V evaluates a state under a policy; Q evaluates a particular first action from that state |
| What does a sparse kernel buy us? | Storage and multiplication focus on possible transitions instead of all next states |
| How does VI differ from PI? | VI repeatedly improves values; PI alternates evaluating a policy and improving its actions |
| Why does Q3 need K samples per state-action pair? | Repeated outcomes estimate that pair's next-state distribution |
| Is Q3 model-free? | No; it explicitly learns a transition model before planning |
| How does the network learn without differentiating the simulator? | Log-probability gradients are weighted by sampled future rewards |
| Why negate the objective for Adam? | The optimizer minimizes a loss, while we want gradient ascent |
| Does smoothing reduce training variance? | It smooths the displayed curve only; the update still uses one trajectory |
| What is the main correctness lesson? | Policies, rewards, simulators, and kernels must share the same state/action conventions and dynamics before results are compared |

Suggested reading order: game and glossary, Q1 helpers/simulator/model, policy evaluation, Q2 solvers, Q3 model estimation, then the neural network, gradient estimator, and optimizer scripts.
