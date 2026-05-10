from matplotlib.pyplot import figure

from Domain.SEQUENCES import SEQ_1
from Domain.STATES import STATES
from Domain.Likelihood import Likelihood
import matplotlib.pyplot as plt
import numpy as np
from numpy.linalg import matrix_power

"""
Sur base de la matrice P estimée au point précédent, calculez les quantités suivantes
pour des valeurs de t croissantes :
— P(Xt = i) en supposant que la première lettre est choisie au hasard, i.e. la lettre
initiale est tirée dans une loi uniforme discrète.

-> est égal à w * P^t


— P(Xt = i) en supposant que la première lettre est toujours C,
— Pt, c’est-à-dire la t-ième puissance de la matrice de transition.

Représentez l’évolution des deux premières grandeurs sur un graphe. Discutez et expli-
quez les résultats obtenus sur base de la théorie.
"""

T = 100


class YPoints:

    def __init__(self, i):
        self.i = i
        self.array = np.array([])

    def append_y(self, powered, w):
        y = (w[0] * powered[0, self.i]
             + w[1] * powered[1, self.i]
             + w[2] * powered[2, self.i]
             + w[3] * powered[3, self.i])

        self.array = np.append(self.array, y)
        return y


def plot_distribution(w, title):
    x_points = np.array([], dtype=int)

    y_points0 = YPoints(0)
    y_points1 = YPoints(1)
    y_points2 = YPoints(2)
    y_points3 = YPoints(3)

    somme = np.array([], dtype=int)

    for t in range(0, T):
        s = (y_points0.append_y(matrix_power(v.P, t), w)
             + y_points1.append_y(matrix_power(v.P, t), w)
             + y_points2.append_y(matrix_power(v.P, t), w)
             + y_points3.append_y(matrix_power(v.P, t), w))

        somme = np.append(somme, s)
        x_points = np.append(x_points, t)

    figure()
    plt.ylim(0, 1.1)
    plt.title(title)
    plt.plot(x_points, y_points0.array, label='A')
    plt.plot(x_points, y_points1.array, label='C')
    plt.plot(x_points, y_points2.array, label='G')
    plt.plot(x_points, y_points3.array, label='T')
    plt.plot(x_points, somme, label='Sum', linestyle='--')
    plt.legend()
    plt.show()


if __name__ == "__main__":
    v = Likelihood(STATES, SEQ_1)
    plot_distribution([.25, .25, .25, .25], "À partir d'une loie uniforme discrère")
    plot_distribution([0, 1, 0, 0], "À partir de C")
