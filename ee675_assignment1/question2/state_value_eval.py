import numpy as np
from induced_kernel import induced_kernel
from induced_reward import induced_reward
def state_value_eval(policy, P_kernel, R_mat):
    gamma = 0.99
    theta = 1e-6 
    P_pi = induced_kernel(P_kernel, policy)
    R_pi = induced_reward(R_mat, policy)
    num_states = policy.shape[0]
    V = np.zeros((num_states, 1), dtype=np.float32)
    iteration_count = 0
    while True:
        V_next = R_pi + gamma * P_pi.dot(V)
        delta = np.max(np.abs(V_next - V))
        V = V_next
        iteration_count += 1
        if delta < theta:
            break
            
    return V
