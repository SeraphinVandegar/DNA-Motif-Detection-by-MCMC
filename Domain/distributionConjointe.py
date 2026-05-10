import numpy as np

np.random.seed(0)
M1 = np.random.rand(4, 4)
M1 = M1 / M1.sum()

M3 = np.array([
    [10, 2, 1, 1],
    [2, 8, 1, 1],
    [1, 1, 6, 2],
    [1, 1, 2, 4]
], dtype=float)

M3 = M3 / M3.sum()

print(M3)
print(M3.sum())

M5 = np.array([
    [0.10, 0.05, 0.02, 0.03],
    [0.05, 0.15, 0.05, 0.05],
    [0.02, 0.05, 0.20, 0.03],
    [0.03, 0.05, 0.03, 0.14]
])

M5 = M5 / M5.sum()

print(M5)
print(M5.sum())