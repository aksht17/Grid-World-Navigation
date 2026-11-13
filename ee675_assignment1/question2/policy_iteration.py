import numpy as np
from q_value_eval import q_value_eval
from induced_policy import induced_policy
def policy_iteration(P_kernel, R_mat):
    num_states = R_mat.shape[0]
    num_actions = R_mat.shape[1]
    current_policy = np.ones((num_states, num_actions), dtype=np.float32) / num_actions
    iteration_count = 0
    max_iterations = 5000 
    while iteration_count < max_iterations:
        iteration_count += 1
        Q_current = q_value_eval(current_policy, P_kernel, R_mat)
        new_policy = induced_policy(Q_current)
        if np.allclose(current_policy, new_policy, atol=1e-6):
            break
        current_policy = new_policy
    return q_value_eval(current_policy, P_kernel, R_mat)