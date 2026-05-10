from random import random


class MarkovChain:

    def __init__(self, P):
        self.P = P

    def pull_next_state(self, currentState: int) -> int:
        r = random()
        i = 0
        threshold = self.P[currentState, i]
        while not threshold > r and i < 4 - 1:
            i += 1
            threshold += self.P[currentState, i]
        return i
