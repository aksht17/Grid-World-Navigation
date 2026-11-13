import numpy as np
import itertools
from helper import xJ1, q09

def a2f(N):
    arr = np.zeros((N * N, N * N, 5))
    for dx, dy in itertools.product(range(1, N + 1), range(1, N + 1)):
        for px, py in itertools.product(range(1, N + 1), range(1, N + 1)):
            b = xJ1(dx, dy, px, py, N)
            v = q09(dx, dy, N)
            arr[(dx - 1) + (dy - 1) * N][(px - 1) + (py - 1) * N][b] = 0.5
            others = [i for i in v if i != b]
            if len(others) > 0:
                p = 0.5 / len(others)
                for i in others:
                    arr[(dx - 1) + (dy - 1) * N][(px - 1) + (py - 1) * N][i] = p
    return arr.reshape(N**4, 5)

policy = a2f

# redundant comment
