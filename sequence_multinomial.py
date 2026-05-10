import math

import numpy as np

from batch_data_interface import BatchData
from sequence_interface import Sequence


class MultinomialBatchData(BatchData):

    def __init__(self, w, raw_sequences):
        self.theta = np.random.rand(w, 4)
        self.dirichlet_weights = np.ones((w, 4))

        self.background_model = np.zeros(4)
        self.background_weights = np.zeros(4)

        self.w = w
        self.sequences = [MultinomialSequence(r_seq, self) for r_seq in raw_sequences]

        init_weights(self)

    def update_params(self):
        """
        To be called if the sequences have been moved and that Theta and Phi have to been updated.
        :param self:
        :return:
        """
        for i in range(self.w):
            self.theta[i] = np.random.dirichlet(self.dirichlet_weights[i])
        self.background_model[:] = self.background_weights / np.sum(self.background_weights)


def init_weights(batchData: MultinomialBatchData):
    for seq in batchData.sequences:
        for i in seq:
            batchData.background_weights[i] += 1
        seq.remove_background_weights_from_current_position()
        seq.add_dirchlet_weights_from_current_position()


class MultinomialSequence(Sequence):

    def __iter__(self):
        return iter(self.sequence)

    def add_background_weights_from_current_position(self):
        for pos in self.motif_positions_range():
            self.batch_data.background_weights[self[pos]] += 1

    def remove_background_weights_from_current_position(self):
        for m_pos in self.motif_positions_range():
            self.batch_data.background_weights[self[m_pos]] -= 1

    def log_likelihood_by_position(self, position):
        log_motif_weight = 0
        for i in range(self.batch_data.w):
            log_motif_weight += math.log(self.batch_data.theta[i, self[position + i]])

        for i in range(self.batch_data.w):
            log_motif_weight -= math.log(self.batch_data.background_model[self[position + i]])

        return log_motif_weight

    def update_motif_position(self):
        self.batch_data.background_model[:] = self.batch_data.background_weights / np.sum(
            self.batch_data.background_weights)

        log_weights = np.array([self.log_likelihood_by_position(pos) for pos in self.possible_motif_positions])
        weights = np.exp(log_weights - np.max(log_weights))
        distribution = weights / np.sum(weights)

        self.remove_dirchlet_weights_from_current_position()
        self.add_background_weights_from_current_position()

        self.motif_position = np.random.choice(self.possible_motif_positions, p=distribution)

        self.add_dirchlet_weights_from_current_position()
        self.remove_background_weights_from_current_position()

    def update_theta(self):
        self.remove_dirchlet_weights_from_current_position()
        for i in range(self.batch_data.w):
            self.batch_data.theta[i] = np.random.dirichlet(self.batch_data.dirichlet_weights[i])
        self.add_dirchlet_weights_from_current_position()
