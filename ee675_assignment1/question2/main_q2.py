import time
import numpy as np
import matplotlib.pyplot as plt
from kernel import kernel
from reward import reward_function
from value_iteration import value_iteration
from policy_iteration import policy_iteration
def run_q2():
    N_list = [4, 6, 8, 10, 12]
    l1_differences = []
    time_vi_list = []
    time_pi_list = []
    
    for n in N_list:
        P = kernel(n)
        R = reward_function(n)
       
        start_vi = time.time()
        Q_vi = value_iteration(P, R)
        end_vi = time.time()
        t_vi = end_vi - start_vi
        time_vi_list.append(t_vi)
        start_pi = time.time()
        Q_pi = policy_iteration(P, R)
        end_pi = time.time()
        t_pi = end_pi - start_pi
        time_pi_list.append(t_pi)
        
        V_vi = np.max(Q_vi, axis=1)
        V_pi = np.max(Q_pi, axis=1)
        l1_diff = np.sum(np.abs(V_vi - V_pi))
        l1_differences.append(l1_diff)   
    plt.figure(1)
    plt.plot(N_list, l1_differences, marker='o', color='purple')
    plt.title('L1 Difference between VI and PI Value Functions')
    plt.xlabel('Grid Size (N)')
    plt.ylabel('L1 Difference (Sum of Absolute Errors)')
    plt.grid(True)
    plt.savefig('Q2_l1_diff_plot.png')
  
    plt.figure(2)
    plt.plot(N_list, time_vi_list, marker='s', label='Value Iteration', color='blue')
    plt.plot(N_list, time_pi_list, marker='^', label='Policy Iteration', color='red')
    plt.title('Total Run Times: VI vs PI')
    plt.xlabel('Grid Size (N)')
    plt.ylabel('Run Time (seconds)')
    plt.legend()
    plt.grid(True)
    plt.savefig('Q2_time_comparison_plot.png')
if __name__ == "__main__":
    run_q2()