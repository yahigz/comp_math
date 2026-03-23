import numpy as np

max_n = 150
t = -30

def calc_exp(n, t):
    curr = 1.0
    result = 1.0
    for i in range(1, n + 1):
        result += curr * t / i
        curr *= t / i
    return result

def acc_fact(n, t):
    return abs(calc_exp(n, t) - np.exp(t))

def acc_theor(n, t):
    fact = 1.0
    for i in range(1, n + 2):
        fact *= t / i
    return abs(fact)

my_exp = [calc_exp(i, t) for i in range(max_n + 1)]
acc_fact_values = [acc_fact(i, t) for i in range(max_n + 1)]
acc_theor_values = [acc_theor(i, t) for i in range(max_n + 1)]
print(acc_fact_values[:-5], acc_theor_values[:-5])

import matplotlib.pyplot as plt

n_values = list(range(max_n + 1))

plt.figure()
plt.plot(n_values, acc_fact_values, color='green', label='acc_fact (empirical)')
plt.plot(n_values, acc_theor_values, color='red', label='acc_theor (theoretical)')
plt.xlabel('n')
plt.ylabel('Absolute error (log scale)')
plt.title(f'Approximation errors for exp({t})')
plt.grid(True, which='both', ls='--', lw=0.5)
plt.legend()
plt.tight_layout()
plt.show()

