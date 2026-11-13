import numpy as np
def induced_reward(R_mat, policy_mat):
    expected_rewards = np.sum(policy_mat * R_mat, axis=1)
    return expected_rewards.reshape(-1, 1)