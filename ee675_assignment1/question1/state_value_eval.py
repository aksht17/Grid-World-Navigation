import numpy as np

def sVV(policy, P, reward):
    gamma = 0.99
    theta = 1e-5
    S, A = policy.shape
    r = (policy * reward).sum(axis=1, keepdims=True)
    V = np.zeros((S, 1), dtype=np.float32)
    for _ in range(5000):
        f = P.dot(V).reshape(S, A)
        e = (policy * f).sum(axis=1, keepdims=True)
        Vn = r + gamma * e
        if np.max(np.abs(Vn - V)) < theta:
            break
        V = Vn
    return V

state_value_eval = sVV

# reverted to original logic
