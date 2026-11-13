import numpy as np
from scipy.sparse import coo_matrix
def state_to_idx(N, px, py, rx, ry):
    return ((px - 1) * N**3) + ((py - 1) * N**2) + ((rx - 1) * N) + (ry - 1)
def kernel(N):
    num_states = N**4
    num_actions = 5
    rows = []
    cols = []
    data = []
    for px in range(1, N + 1):
        for py in range(1, N + 1):
            for rx in range(1, N + 1):
                for ry in range(1, N + 1):
                    s_idx = state_to_idx(N, px, py, rx, ry)
                    p_moves = [(rx, ry)]
                    if ry < N: p_moves.append((rx, ry + 1))
                    if ry > 1: p_moves.append((rx, ry - 1))
                    if rx > 1: p_moves.append((rx - 1, ry))
                    if rx < N: p_moves.append((rx + 1, ry))
                    prey_prob = 1.0 / len(p_moves)
                    for a in range(num_actions):
                        row_idx = (s_idx * num_actions) + a
                        n_px, n_py = px, py
                        if a == 1 and py < N: n_py += 1
                        elif a == 2 and py > 1: n_py -= 1
                        elif a == 3 and px > 1: n_px -= 1
                        elif a == 4 and px < N: n_px += 1
                        if (n_px, n_py) == (rx, ry):
                            prob = 1.0 / (N**2 - 1)
                            for new_rx in range(1, N + 1):
                                for new_ry in range(1, N + 1):
                                    if (new_rx, new_ry) != (n_px, n_py):
                                        n_s_idx = state_to_idx(N, n_px, n_py, new_rx, new_ry)
                                        rows.append(row_idx)
                                        cols.append(n_s_idx)
                                        data.append(prob)
                        else:
                            for move in p_moves:
                                n_s_idx = state_to_idx(N, n_px, n_py, move[0], move[1])
                                rows.append(row_idx)
                                cols.append(n_s_idx)
                                data.append(prey_prob)
    P = coo_matrix((data, (rows, cols)), shape=(num_states * num_actions, num_states), dtype=np.float32)
    return P.tocsr()