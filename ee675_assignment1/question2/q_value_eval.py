import numpy as np
from state_value_eval import state_value_eval
def q_value_eval(policy, P_kernel, R_mat):
    gamma = 0.99
    num_states = policy.shape[0]
    num_actions = policy.shape[1]
    V = state_value_eval(policy, P_kernel, R_mat)
    Q = np.zeros((num_states, num_actions), dtype=np.float32)
    expected_future = np.asarray(P_kernel.dot(V)).reshape((num_states, num_actions))
    Q = R_mat + (gamma * expected_future)
    return Q
