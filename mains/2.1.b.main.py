from random import randint, random

from Domain.distributionConjointe import M1, M5, M3
from Domain.frequencyPlotter import StateFrequencyPlotter


def p_x(P, y):
    return P[0, y] + P[1, y] + P[2, y] + P[3, y]


def p_y(P, x):
    return P[x, 0] + P[x, 1] + P[x, 2] + P[x, 3]


if __name__ == "__main__":
    x = randint(0, 3)
    y = randint(0, 3)


    def update_x():
        global x
        px = p_x(m, y)

        r = random()
        s = 0
        for j in range(0, 4):
            s += m[j, y] / px
            if r < s:
                x = j
                return


    def update_y():
        global y
        py = p_y(m, x)

        r = random()
        s = 0
        for j in range(0, 4):
            s += m[x, j] / py
            if r < s:
                y = j
                return


    states = {
        "{0,0}": 0,
        "{0,1}": 1,
        "{0,2}": 2,
        "{0,3}": 3,

        "{1,0}": 4,
        "{1,1}": 5,
        "{1,2}": 6,
        "{1,3}": 7,

        "{2,0}": 8,
        "{2,1}": 9,
        "{2,2}": 10,
        "{2,3}": 11,

        "{3,0}": 12,
        "{3,1}": 13,
        "{3,2}": 14,
        "{3,3}": 15
    }


    def simulate():
        for _ in range(0, 100_000 // 2):
            i = randint(0, 1)
            if i == 0:
                update_x()
            else:
                update_y()
            sfp.increment_state("{" + str(x) + "," + str(y) + "}")



    m = M3
    sfp = StateFrequencyPlotter(states)
    simulate()
    sfp.plot("M3")

    m = M5
    sfp = StateFrequencyPlotter(states)
    simulate()
    sfp.plot("M5")
