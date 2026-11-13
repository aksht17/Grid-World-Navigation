import numpy as np
def reward_function(N):
    num_states = N**4
    num_actions = 5
    R = np.zeros((num_states, num_actions), dtype=np.float32)
    for px in range(1, N + 1):
        for py in range(1, N + 1):
            for rx in range(1, N + 1):
                for ry in range(1, N + 1):
                    s_idx = ((px - 1) * N**3) + ((py - 1) * N**2) + ((rx - 1) * N) + (ry - 1)
                    for a in range(num_actions):
                        n_px, n_py = px, py
                        if a == 1 and py < N: n_py += 1
                        elif a == 2 and py > 1: n_py -= 1
                        elif a == 3 and px > 1: n_px -= 1
                        elif a == 4 and px < N: n_px += 1
                        if (n_px, n_py) == (rx, ry):
                            R[s_idx, a] = 1.0
                            
    return R
