import numpy as np
import scipy.sparse as sp

def iK(P, policy):
    S, A = policy.shape
    D = sp.diags(policy.flatten())
    Ps = D.dot(P)
    rows = np.repeat(np.arange(S), A)
    cols = np.arange(S * A)
    data = np.ones(S * A, dtype=np.float32)
    M = sp.csr_matrix((data, (rows, cols)), shape=(S, S * A))
    return M.dot(Ps)

induced_kernel = iK

# redundant alias
