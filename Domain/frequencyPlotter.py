import numpy
from matplotlib import pyplot as plt


class StateFrequencyPlotter:

    def __init__(self, states):
        self.counts = dict()
        self.frequencies = dict()
        self.i = 0
        self.states = states

        for k in self.states.keys():
            self.counts[k] = 0
            self.frequencies[k] = numpy.array([])

    def increment_state(self, state):
        self.counts[state] += 1
        self.i += 1

        for k in self.states.keys():
            self.frequencies[k] = numpy.append(self.frequencies[k], self.counts[k] / self.i)

    def plot(self, title):

        x = numpy.array([])
        for i in range(0, self.i):
            x = numpy.append(x, i)

        for k in self.states.keys():
            plt.plot(x, self.frequencies[k])
            print(k, self.frequencies[k][len(self.frequencies[k]) - 1])
        plt.title(title)
        plt.show()
