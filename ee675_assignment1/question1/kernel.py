import numpy as np
import itertools
import scipy.sparse as sp
from helper import p0p
from simulator import simulator

def u8u8(N):
    S = N**4
    A = 5
    poss = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]
    rows = np.zeros(50 * S, dtype=np.int32)
    cols = np.zeros(50 * S, dtype=np.int32)
    vals = np.zeros(50 * S, dtype=np.float32)
    ptr = 0
    for dx, dy in itertools.product(range(1, N + 1), range(1, N + 1)):
        for px, py in itertools.product(range(1, N + 1), range(1, N + 1)):
            s = p0p(dx, dy, px, py, N)
            for act_idx in range(5):
                nd, pp, _ = simulator(N, np.array([dx, dy]), np.array([px, py]), poss[act_idx])
                nexts = []
                for px2, py2 in poss:
                    nx = px + px2
                    ny = py + py2
                    if 1 <= nx <= N and 1 <= ny <= N:
                        nexts.append((nx, ny))
                p = 1.0 / len(nexts)
                row = s * A + act_idx
                for nx, ny in nexts:
                    if nd[0] == nx and nd[1] == ny:
                        prob = p / ((N**2) - 1)
                        for x in range(1, N + 1):
                            for y in range(1, N + 1):
                                if x != nd[0] or y != nd[1]:
                                    ns = p0p(nd[0], nd[1], x, y, N)
                                    rows[ptr] = row
                                    cols[ptr] = ns
                                    vals[ptr] = prob
                                    ptr += 1
                    else:
                        ns = p0p(nd[0], nd[1], nx, ny, N)
                        rows[ptr] = row
                        cols[ptr] = ns
                        vals[ptr] = p
                        ptr += 1
    return sp.csr_matrix((vals[:ptr], (rows[:ptr], cols[:ptr])), shape=(S * A, S))

kernel = u8u8

# redundant formatting comment
