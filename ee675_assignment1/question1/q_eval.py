import numpy as np
from state_value_eval import state_value_eval

def qv9(policy, P, reward):
    gamma = 0.99
    S, A = policy.shape
    V = state_value_eval(policy, P, reward)
    ef = P.dot(V).reshape(S, A)
    return reward + gamma * ef

q_value_eval = qv9

# redundant comment
