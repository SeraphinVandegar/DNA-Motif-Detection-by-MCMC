from Domain.MarkovChain import MarkovChain
import numpy as np

class Likelihood(MarkovChain):

    def __init__(self, state_to_index: dict[str, int], sequence: str):
        states = state_to_index

        shape_len = len(state_to_index)

        state_counts = np.zeros(shape_len)
        transitions_count = np.zeros((shape_len, shape_len))

        for s in range(0, len(sequence) - 1):
            i = state_to_index[sequence[s]]
            j = state_to_index[sequence[s + 1]]

            state_counts[i] += 1
            transitions_count[i, j] += 1

        P = np.zeros((shape_len, shape_len))

        for i in range(0, shape_len):
            for j in range(0, shape_len):
                P[i, j] = transitions_count[i, j] / state_counts[i]

        super().__init__(P)