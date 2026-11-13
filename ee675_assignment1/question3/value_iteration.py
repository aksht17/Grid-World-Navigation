import numpy as np

def value_iteration(P, R, gamma=0.99, epsilon=1e-6):
    S, A = R.shape
    V = np.zeros(S, dtype=np.float32)
    failure = False
    
    try:
        while True:
            # P is (S*A, S). V is (S,). P.dot(V) results in (S*A,).
            # We reshape to (S, A) to align with the Reward matrix.
            expected_v = P.dot(V).reshape(S, A)
            Q = R + gamma * expected_v
            
            V_new = np.max(Q, axis=1)
            
            if np.max(np.abs(V_new - V)) < epsilon:
                break
            V = V_new
            
        Q_final = R + gamma * P.dot(V).reshape(S, A)
        
    except Exception as e:
        print(f"Value Iteration failed: {e}")
        failure = True
        Q_final = R
        
    return Q_final, failure