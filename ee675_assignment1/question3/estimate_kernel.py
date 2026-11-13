import scipy.sparse as sp
import numpy as np
import itertools
from simulator import simulator

def get_state_idx(dx, dy, px, py, N):
    pred_idx = (dx - 1) + (dy - 1) * N
    prey_idx = (px - 1) + (py - 1) * N
    return pred_idx * (N**2) + prey_idx

def estimate_kernel(N, K):
    S = N**4
    A = 5
    possibilities = [(0,0), (0,1), (0,-1), (1,0), (-1,0)]
    total_samples = S * A * K
    
    # Pre-allocate arrays for maximum efficiency
    row_indices = np.zeros(total_samples, dtype=np.int32)
    col_indices = np.zeros(total_samples, dtype=np.int32)
    values = np.zeros(total_samples, dtype=np.float32)
    
    idx = 0
    for dx, dy in itertools.product(range(1, N+1), range(1, N+1)):
        for px, py in itertools.product(range(1, N+1), range(1, N+1)):
            s = get_state_idx(dx, dy, px, py, N)
            
            for i in range(len(possibilities)):
                row = s * A + i
                for _ in range(K):
                    retd, retp, _ = simulator(N, np.array([dx,dy]), np.array([px,py]), possibilities[i])
                    next_s = get_state_idx(retd[0], retd[1], retp[0], retp[1], N)
                    
                    row_indices[idx] = row
                    col_indices[idx] = next_s
                    values[idx] = 1.0 / float(K)
                    idx += 1
                    
    # Duplicate indices are automatically summed by csr_matrix
    estimate_kernel_ = sp.csr_matrix((values, (row_indices, col_indices)), shape=(S * A, S))
    return estimate_kernel_