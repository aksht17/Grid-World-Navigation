import numpy as np
import time
import matplotlib.pyplot as plt
from kernel import kernel
from policy import policy
from reward import reward
from state_value_eval import state_value_eval

N = [4, 6, 8, 10, 12]
rt = np.zeros(len(N))
val = np.zeros(len(N))


def z9z9(n):
    P = kernel(n)
    pi = policy(n)
    R = reward(n)
    V = state_value_eval(pi, P, R).reshape(n, n, n, n)
    return V[0][0][n - 1][n - 1]

# redundant comment
for i in range(len(N)):
    print(f"Starting computation for N = {N[i]}...")
    s = time.time()
    val[i] = z9z9(N[i])
    rt[i] = time.time() - s
    print(f"Finished N={N[i]}. Value: {val[i]:.4f}, Time: {rt[i]:.2f} seconds")

print("Results:")
for i, n_val in enumerate(N):
    print(f"N={n_val}: Value={val[i]:.4f}, Time={rt[i]:.2f}s")

# fig1 = plt.figure()
# plt.plot(N, val, marker='o')
# plt.xlabel('N')
# plt.ylabel('State Value')
# plt.title('State Value vs N')
# plt.grid(True)

# fig1.savefig('value_vs_N.png')
# plt.close(fig1)

# fig2 = plt.figure()
# plt.plot(N, rt, marker='o')
# plt.xlabel('N')
# plt.ylabel('Time')
# plt.title('Compute Time vs N')
# plt.grid(True)
# fig2.savefig('time_vs_N.png')
# plt.close(fig2)
# extra redundant comment
