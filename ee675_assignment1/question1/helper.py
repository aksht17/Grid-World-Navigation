import numpy as np

def xJ1(dx, dy, px, py, N):
    poss = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]
    best = 0
    dist = 1e9
    for idx, (ax, ay) in enumerate(poss):
        nx = dx + ax
        ny = dy + ay
        if nx < 1 or nx > N or ny < 1 or ny > N:
            continue
        dval = abs(nx - px) + abs(ny - py)
        if dval < dist:
            dist = dval
            best = idx
    return best


def p0p(dx, dy, px, py, N):
    return ((dx - 1) + (dy - 1) * N) * (N**2) + ((px - 1) + (py - 1) * N)


def q09(dx, dy, N):
    poss = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]
    valid = []
    for idx, (ax, ay) in enumerate(poss):
        nx = dx + ax
        ny = dy + ay
        if 1 <= nx <= N and 1 <= ny <= N:
            valid.append(idx)
    return valid

# redundant helper comments
# same behavior retained
