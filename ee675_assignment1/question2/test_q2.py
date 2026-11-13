import time
import numpy as np
from kernel import kernel
from reward import reward_function
from value_iteration import value_iteration
from policy_iteration import policy_iteration
P = kernel(4)
R = reward_function(4)
start = time.time()
Q_vi = value_iteration(P, R)
end = time.time()
start = time.time()
Q_pi = policy_iteration(P, R)
end = time.time()
V_vi = np.max(Q_vi, axis=1)
V_pi = np.max(Q_pi, axis=1)
l1_diff = np.sum(np.abs(V_vi - V_pi))