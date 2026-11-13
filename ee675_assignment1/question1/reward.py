import numpy as np
import itertools

def r22(N):
    arr = np.zeros((N * N, N * N, 5), dtype=np.float32)
    poss = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]
    for dx, dy in itertools.product(range(1, N + 1), range(1, N + 1)):
        for px, py in itertools.product(range(1, N + 1), range(1, N + 1)):
            for i, a in enumerate(poss):
                nx = dx + a[0]
                ny = dy + a[1]
                if not (1 <= nx <= N and 1 <= ny <= N):
                    nx, ny = dx, dy
                vm = []
                for pa in poss:
                    x = px + pa[0]
                    y = py + pa[1]
                    if 1 <= x <= N and 1 <= y <= N:
                        vm.append((x, y))
                if (nx, ny) in vm:
                    arr[(dx - 1) + (dy - 1) * N][(px - 1) + (py - 1) * N][i] = 1.0 / len(vm)
    return arr.reshape(N**4, 5)

reward = r22

# commented redundancy
