import math

import numpy as np

from batch_data_interface import BatchData
from utils.raw_sequences_factory import load_raw_sequences_from_file
from sequence_interface import Sequence

from gibbs_loop import gibbs_loop
from utils.utils import save_positions_with_highest_likelihood, overall_log_likelihood


class MarkovBatchData(BatchData):

    def __init__(self, w, raw_sequences):
        self.background_model = np.zeros((4, 4))
        self.background_weights = np.ones((4, 4))
        self.background_weights = self.background_weights / 2

        self.theta = np.random.rand(w, 4)
        self.dirichlet_weights = np.ones((w, 4))

        self.w = w

        self.sequences = [MarkovSequence(r_seq, self) for r_seq in raw_sequences]

        init_weights(self)

    def update_params(self):
        for i in range(self.w):
            self.theta[i] = np.random.dirichlet(self.dirichlet_weights[i])
        self.background_model[:] = self.background_weights / self.background_weights.sum(axis=1, keepdims=True)


def init_weights(batch_data: MarkovBatchData):
    for seq in batch_data.sequences:
        for i, j in seq:
            batch_data.background_weights[seq[i], seq[j]] += 1
        seq.add_dirchlet_weights_from_current_position()
        seq.remove_background_weights_from_current_position()


class MarkovSequence(Sequence):

    def __iter__(self):
        for i in range(len(self.sequence) - 1):
            yield i, i + 1

    def markov_transitions_on_motif(self):
        for i in range(self.batch_data.w - 1):
            yield i + self.motif_position, i + self.motif_position + 1

    def add_background_weights_from_current_position(self):
        for i, j in self.markov_transitions_on_motif():
            self.batch_data.background_weights[self[i], self[j]] += 1

    def remove_background_weights_from_current_position(self):
        for i, j in self.markov_transitions_on_motif():
            self.batch_data.background_weights[self[i], self[j]] -= 1

    def log_likelihood_by_position(self, position):
        log_weight = 0
        for i in range(self.batch_data.w):
            log_weight += math.log(self.batch_data.theta[i, self[position + i]])

        for i in range(self.batch_data.w - 1):
            log_weight -= math.log(self.batch_data.background_model[self[position + i], self[position + i + 1]])

        return log_weight

    def update_motif_position(self):
        self.batch_data.background_model[:] = self.batch_data.background_weights / np.sum(
            self.batch_data.background_weights,
            axis=0,
            keepdims=True)

        log_weights = np.array([self.log_likelihood_by_position(pos) for pos in self.possible_motif_positions])
        weights = np.exp(log_weights - np.max(log_weights))
        distribution = weights / np.sum(weights)

        self.set_motif_position(np.random.choice(self.possible_motif_positions, p=distribution))

    def update_theta(self):
        self.remove_dirchlet_weights_from_current_position()
        for i in range(self.batch_data.w):
            self.batch_data.theta[i] = np.random.dirichlet(self.batch_data.dirichlet_weights[i])
        self.add_dirchlet_weights_from_current_position()
