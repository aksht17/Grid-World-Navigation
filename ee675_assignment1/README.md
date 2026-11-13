# EE675 Assignment 1: Tabular Predator-Prey Experiments

Read the [complete project guide](../README.md) for a beginner-friendly explanation of the game, MDPs, Bellman equations, every source file, results, assignment requirements, and implementation limitations.

This folder contains all three questions:

| Folder | Experiment | Current configuration |
| --- | --- | --- |
| `question1/` | Evaluate a fixed stochastic chasing policy | N = 4, 6, 8, 10, 12 |
| `question2/` | Compare value iteration and policy iteration | N = 4, 6, 8, 10, 12 |
| `question3/` | Estimate transition probabilities from simulator samples, then run value iteration | N = 5; K = 5, 10, 15, 20, 25; seeds = 1, 2, 3, 4, 5 |

## Run

Install NumPy, SciPy, and Matplotlib in your Python environment. From this `ee675_assignment1` directory, with that environment active:

```powershell
Push-Location question1
python main_q1.py
Pop-Location

Push-Location question2
python main_q2.py
Pop-Location

Push-Location question3
python main_q3.py
Pop-Location
```

Question 1 prints values and runtimes. Its plot-generation blocks are commented out; uncomment them to regenerate `value_vs_N.png` and `time_vs_N.png`.

Question 2 saves `Q2_l1_diff_plot.png` and `Q2_time_comparison_plot.png`. Question 3 saves `Q3_mean.png` and `Q3_std.png`. Output filenames are relative to the current working directory, and existing same-named images are overwritten. Question 3's full configuration makes 1,171,875 simulator calls.

## Interpreting the results

The [original assignment](../EE675_Assignment1.pdf) requests larger N values for Questions 1 and 2 than the current runners use. The [submitted report](ee675_230102_Akshat_Singhania.pdf) and saved figures are included, but the source is the authority for current behavior.

Important implementation differences are explained in the [main guide](../README.md#12-implementation-differences-and-limitations):

- Question 1's simulator and analytical model use different prey boundary distributions.
- Question 2 uses a different capture-timing convention from the simulators.
- Question 3 mixes state encodings, action orders, and capture rules between its estimated model and exact baseline/reward table.
- Question 3 plots state-value errors, although the assignment requests Q-function errors.
- `test_q2.py` performs calculations but has no assertions or printed summary.

These differences must be addressed before claiming a controlled comparison or convergence of estimated dynamics to the exact baseline. The root README records small execution checks and distinguishes saved observations from claims requiring further validation.
