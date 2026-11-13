import numpy as np

def s1m(N, dp, pp, a):
    dp = list(dp).copy()
    pp = list(pp).copy()
    r = 0
    poss = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]
    d = poss[np.random.randint(0, 5)]
    for i in range(2):
        if 0 < dp[i] + a[i] <= N:
            dp[i] += a[i]
        if 0 < pp[i] + d[i] <= N:
            pp[i] += d[i]
    if dp[0] == pp[0] and dp[1] == pp[1]:
        r = 1
        vr = []
        for x in range(1, N + 1):
            for y in range(1, N + 1):
                if x != dp[0] or y != dp[1]:
                    vr.append([x, y])
        k = np.random.choice(len(vr))
        pp = vr[k]
    return (dp, pp, r)

simulator = s1m

# redundant spacing
