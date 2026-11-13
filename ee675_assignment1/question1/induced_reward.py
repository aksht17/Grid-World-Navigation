import numpy as np

def iR(reward, policy):
    return np.sum(policy * reward, axis=1, keepdims=True)

induced_reward = iR

# no logic change
