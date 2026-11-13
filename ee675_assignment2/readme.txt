EE675 Assignment 2: Neural Policy-Gradient Experiments
====================================================

Start with ../README.md for the complete project explanation, assignment mapping,
mathematics, source-file guide, saved figures, setup, and implementation caveats.
The original specification is ../EE675_Assignment2.pdf.
The submitted report is ee675_assignment2.pdf in this directory.

WHAT THIS FOLDER DOES
--------------------
A predator chases a random prey on a 4x4 grid. It starts at (1,1), while the prey
starts at (4,4). A catch gives reward 1 and triggers prey respawn; the game
continues. Other steps give reward 0. The discount factor is 0.99.

policy_network.py:
  Four coordinates normalized to [0,1], then Linear(4,64), ReLU,
  Linear(64,64), ReLU, Linear(64,5). The network returns logits.
  Categorical(logits=...) supplies action probabilities, sampling, and log_prob.

simulator.py:
  Actions are stay, (0,1), (0,-1), (1,0), (-1,0).
  The prey samples all five commands uniformly; invalid moves become stay.
  Capture is checked after both objects move. Respawn excludes the predator cell.

gradient_estimate.py:
  Samples one trajectory from the fixed initial positions.
  Length is min(Geometric(0.01), 300).
  Computes discounted returns-to-go and sums log_prob * return-to-go.
  Returns that differentiable surrogate and a discounted reward for logging.
  The caller uses backward() to calculate parameter gradients.

simple_SGA.py:
  Manual gradient ascent, learning rate 0.001, 1000 updates.

adam_optimizer.py:
  Adam minimizes the negative surrogate, learning rate 0.001, 1000 updates.

HOW TO RUN
----------
Install torch, numpy, and matplotlib in the Python environment you will use.
From this directory, with that environment active:

  python simple_SGA.py
  python adam_optimizer.py

Each runner initializes a separate network, prints a return per update, and saves
its learning-curve PNG in the current working directory. Existing same-named
PNGs are overwritten. No interactive game or model checkpoint is produced.

OUTPUTS
-------
  sga_learning_curve.png
  adam_learning_curve.png

Each plot contains raw returns and a 20-update moving average. Smoothing is only
for visualization, not part of the policy update. The Python functions return
(network, reward_log), but command-line execution does not save either as data.

REPRODUCIBILITY AND LIMITS
-------------------------
The runners do not set random seeds. Set both numpy.random.seed(...) and
torch.manual_seed(...) before constructing the network for a repeatable run.
Training uses one trajectory per update, so returns can be highly variable.

There is no return normalization, learned baseline, action mask, entropy bonus,
gradient clipping, or multi-trajectory batch. The current code combines geometric
stopping with explicit discounting and a 300-step cap; it should not be described
as a verified unbiased gradient estimator for the original discounted objective.
See the derivation in the root README.

The saved Adam curve is generally higher during much of its later training, but
single unseeded runs do not prove faster convergence. The report's [-1,1] input
normalization and uniform-valid-move descriptions differ from the actual source.
There is no solution/ subfolder or LaTeX report source in this checkout.
