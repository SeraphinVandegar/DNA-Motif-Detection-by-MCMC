from Domain.SEQUENCES import SEQ_1
from Domain.STATES import STATES
from Domain.Likelihood import Likelihood
from numpy.linalg import matrix_power

import numpy as np

"""
En déduire la distribution stationnaire1 π∞de la chaine de Markov définie par [π∞]j=
limt→∞P(Xt = j).

π∞ ≈ [0.28814407, 0.34967484, 0.20910455, 0.15307654
"""
if __name__ == "__main__":
    v = Likelihood(STATES, SEQ_1)
    i = 1
    while not np.array_equal(matrix_power(v.P, i), matrix_power(v.P, i + 1)):
        i = i + 1

    print(i)
    print(matrix_power(v.P, i - 1))
    print(matrix_power(v.P, i - 1) - matrix_power(v.P, i))
    print(matrix_power(v.P, i) - matrix_power(v.P, i + 1))
    print(matrix_power(v.P, i + 1) - matrix_power(v.P, i + 2))
    print("DISTRIBUTION STATIONNAIRE")
    print(matrix_power(v.P, i))
