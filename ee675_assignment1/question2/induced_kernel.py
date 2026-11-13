import numpy as np
from scipy.sparse import coo_matrix
def induced_kernel(P_kernel, policy):
    num_states = policy.shape[0]
    num_actions = policy.shape[1]
    rows = []
    cols = []
    data = []
    for s in range(num_states):
        for a in range(num_actions):
            prob = policy[s, a]
            if prob > 0:
                rows.append(s)
                cols.append((s * num_actions) + a)
                data.append(prob)
    Pi_mat = coo_matrix((data, (rows, cols)), shape=(num_states, num_states * num_actions), dtype=np.float32)
    P_pi = Pi_mat.tocsr().dot(P_kernel)
    
    return P_pi