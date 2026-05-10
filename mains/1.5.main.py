"""
Calculez et comparez les fréquences d’apparition des lettres A, C, G, T dans les trois
séquences fournies. Calculez ensuite les probabilités que les trois séquences (deux autres?) (est-ce vraiment absurde de calculer cela par apport à la premi!re elle-même?) aient été
générées par la chaîne de Markov estimée sur base de la première. Que pouvez-vous
conclure de cette expériences?

"""
import math

from Domain.SEQUENCES import SEQ_1, SEQ_3, SEQ_2
from Domain.STATES import STATES
from Domain.Likelihood import Likelihood
from numpy.linalg import matrix_power


def transtions_probabilities(P, seq):
    log_likelihood = 0
    for i in range(len(seq)-1):
        stateA = STATES[seq[i]]
        stateB = STATES[seq[i + 1]]
        log_likelihood += math.log(P[stateA, stateB])
    return log_likelihood


if __name__ == "__main__":
    v1 = Likelihood(STATES, SEQ_1)
    v2 = Likelihood(STATES, SEQ_2)
    v3 = Likelihood(STATES, SEQ_3)

    print("P de SEQ 1")
    print(v1.P)
    print("P de SEQ 2")
    print(v2.P)
    print("P de SEQ 3")
    print(v3.P)

    print("P de SEQ 2 Puissance 1000 | Distribution Stationnaire de SEQ 2")
    print(matrix_power(v2.P, 1000))
    print("P de SEQ 3 Puissance 1000 | Distribution Stationnaire de SEQ 3")
    print(matrix_power(v3.P, 1000))

    print(transtions_probabilities(v1.P, SEQ_1))
    print(transtions_probabilities(v1.P, SEQ_2))
    print(transtions_probabilities(v1.P, SEQ_3))
