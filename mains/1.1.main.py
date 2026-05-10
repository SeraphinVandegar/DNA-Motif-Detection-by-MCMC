"""
Utilisez la méthode du maximum de vraisemblance pour construire la matrice de tran-
sition P avec [P]i,j= P(Xt+1 = j|Xt = i) (où les états A, C, G, T sont numérotés
respectivement 1, 2, 3, 4) d’une chaîne de Markov modélisant la séquence seq1 fournie.
Représentez le diagramme d’états de la chaîne correspondante.
"""
from Domain.SEQUENCES import SEQ_1
from Domain.STATES import STATES
from Domain.Likelihood import Likelihood

if __name__ == "__main__":
    solution = Likelihood(
        STATES,
        SEQ_1
    )
    print(len(solution.P))

    # check lines
    for i in range(len(solution.P)):
        sum = 0
        for j in range(len(solution.P)):
            sum += solution.P[i, j]
        print(i, sum)
