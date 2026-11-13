import numpy as np
def value_iteration(P_kernel, R_mat):
    num_states = R_mat.shape[0]
    num_actions = R_mat.shape[1]
    gamma = 0.99
    epsilon = 1e-6
    V = np.zeros((num_states, 1), dtype=np.float32)
    iterations = 0
    while True:
        expected_future = np.asarray(P_kernel.dot(V))
        expected_future_reshaped = expected_future.reshape((num_states, num_actions))
        Q_temp = R_mat + (gamma * expected_future_reshaped)
        V_new = np.max(Q_temp, axis=1).reshape((num_states, 1))
        max_diff = np.max(np.abs(V_new - V))
        V = V_new
        iterations += 1
        if max_diff < epsilon:
            break
    final_future = np.asarray(P_kernel.dot(V)).reshape((num_states, num_actions))
    Q_optimal = R_mat + (gamma * final_future)
    
    return Q_optimal