import numpy as np
def induced_policy(Q_mat):
    num_states = Q_mat.shape[0]
    num_actions = Q_mat.shape[1]
    pi = np.zeros((num_states, num_actions), dtype=np.float32)
    for s in range(num_states):
        max_q = np.max(Q_mat[s, :])
        best_actions = []
        for a in range(num_actions):
            if abs(Q_mat[s, a] - max_q) < 1e-5:
                best_actions.append(a)
        prob = 1.0 / len(best_actions)
        for a in best_actions:
            pi[s, a] = prob
            
    return pi