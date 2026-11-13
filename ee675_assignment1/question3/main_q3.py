import numpy as np
import matplotlib.pyplot as plt
import gc
from kernel import kernel
from reward import reward
from value_iteration import value_iteration
from estimate_kernel import estimate_kernel

def main():
    N = 5
    K_values = np.array([5, 10, 15, 20, 25])
    seeds = np.array([1, 2, 3, 4, 5])
    
    # 1. Exact computations
    print("Computing exact Kernel and Value Iteration...")
    P_exact = kernel(N)
    R_exact = reward(N)
    Q_exact, _ = value_iteration(P_exact, R_exact)
    V_exact = np.max(Q_exact, axis=1)
    
    computed_diffs = np.zeros((len(seeds), len(K_values)))
    
    # 2. Iteration over seeds and K
    for i, seed in enumerate(seeds):
        np.random.seed(seed)
        print(f"Running trials for Seed: {seed}")
        
        for j, k in enumerate(K_values):
            P_est = estimate_kernel(N, k)
            Q_est, _ = value_iteration(P_est, R_exact)
            V_est = np.max(Q_est, axis=1)
            
            # L1 Difference Calculation
            l1_diff = np.sum(np.abs(V_est - V_exact))
            computed_diffs[i, j] = l1_diff
            
            # Free memory
            del P_est, Q_est, V_est
            gc.collect()

    # 3. Statistics
    mean_diff = np.mean(computed_diffs, axis=0)
    std_diff = np.std(computed_diffs, axis=0)

    # 4. Plotting Results
    plt.figure(figsize=(6, 4))
    plt.plot(K_values, mean_diff, '-o', color='blue')
    plt.xlabel('K')
    plt.ylabel('Mean L1 Difference')
    plt.title('Mean L1 Difference vs K')
    plt.grid(True)
    plt.xticks(K_values)
    plt.savefig('Q3_mean.png')
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(K_values, std_diff, '-o', color='blue')
    plt.xlabel('K')
    plt.ylabel('Std Dev of L1 Difference')
    plt.title('Std Dev of L1 Difference vs K')
    plt.grid(True)
    plt.xticks(K_values)
    plt.savefig('Q3_std.png')
    plt.close()
    
    print("Done! Plots saved as Q3_mean.png and Q3_std.png.")

if __name__ == '__main__':
    main()